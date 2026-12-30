# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Plain-language catalog of the job types for the dashboard's job menu and New job form.

The settings dataclasses carry the code's own notes (what was measured, why a default is what it is); this module
says the same things in the words of a cryo-EM user: a display name, the processing stage (group), one sentence on
what the job does, what it needs, and for every setting a short label, a plain help text, basic / advanced, a
section for the advanced ones and the fixed choices where a text setting takes them. Nothing here changes a job:
`annotate` only adds keys to jobspec.describe() output. tests/test_uimeta.py fails when a registered job type, a
setting or an input has no entry here, so a new setting gets its plain words with its code.

Per setting:
    label     short, sentence case, with the unit
    help      what it changes and when to change it
    level     "basic" (what most users set) or "advanced"
    section   group of advanced settings ("Alignment", "Masking", ...), "" for basic ones. A type with its own "sections"
              list (3D refinement forms) draws them as foldable sections in that order (REFINE3D_SECTIONS)
    choices   [[value, label], ...] when the value is one of a fixed set (or a suggestion list if `free`)
    free      True: choices are suggestions, other values are allowed too (e.g. a job number or a file path)
    job_types the job types a job-number setting refers to (0 or empty: none)
"""
from __future__ import annotations

from .project import SET_JOBS

# --------------------------------------------------------------------------------------------- groups and order
GROUPS = (
    ("Movies & micrographs", ("DownloadEMPIAR", "Import", "MotionCtf", "RefitCtf", "ImportMicrographs", "Curate", "Starred",
                              "MicrographSubset", "Denoise")),
    ("Particles", ("Pick", "ManualPick", "DeepPick", "ReviewPicks", "MergePicks", "FilamentPick", "FilamentNet", "TemplateMatch", "ImportPicks",
                   "Extract", "ImportParticles", "SimulateParticles", "ParticleSets")),
    ("2D", ("Class2D", "Select", "MapScore", "ClassAverages")),
    ("3D", ("InitialModel", "AmyloidInitialModel", "Refine3D", "HeteroRefine", "Class3D", "LocalRefine", "Reconstruct",
            "SubParticles", "ParticleCurve", "BestMicrographs", "RebalanceViews", "Sieve")),
    ("Particle corrections", ("CtfRefine", "Polish", "RefineChain", "AttributeGains")),
    ("Variability", ("Modes3D", "ModeMaps", "StatePathway", "ModelMorph", "MultiBody")),
    ("Maps", ("ImportMap", "MaskCreate", "Sharpen", "DensityModify", "HelicalSymmetry", "HelicalIndex", "HelicalScan", "HelicalSearch",
              "VolumeTools",
              "Projections", "SymmetryHint")),
    ("Atomic models", ("FitModel", "ModelFromSequence", "Structor", "RefineModel", "ModelValidate", "LigandReport", "LigandRestraints",
                       "UnexplainedDensity", "Interfaces", "ModelMap")),
    ("Tomography", ("TomoImport", "TomoMotionCtf", "TomoAlign", "TomoReconstruct", "TomoPick", "TomoHandPick", "TomoExtract",
                    "TomoReconstructParticle", "TomoRefine3D", "TomoCtfRefine", "TomoPolish", "TomoClass3D",
                    "MembraneSegment", "TomoDewedge", "PlaceMolecules", "TomoImportDynamo", "DownloadCZPortal", "TomoCropSubvolumes",
                    "SubtomoRefine", "TomoExportDynamo", "TomoExportWarp")),
    ("Utilities", ("Subtract", "SymExpand", "ExportParticles", "ExportPicks")),
)
GROUP_NAMES = tuple(g for g, _ in GROUPS)
# job types left out of the New job list, the command palette and Next suggestions: their old jobs
# open, rerun and copy as before, and the Python API / MCP still make them. Each with the reason shown on its form
HIDDEN = {
    # (one job type for the helical symmetry)
    **{t: "Hidden from the New job list: merged into Helical symmetry, which runs this method with the same settings "
          "from whatever inputs are given." for t in ("HelicalIndex", "HelicalScan", "HelicalSearch")},
}
# settings left out of the New job form: research options whose record says they did not
# help. The Python API, MCP and scripts still set them (records use them); a copied or rerun job keeps its value (the
# form carries it unseen, dash.js). Each with the reason shown (annotate: hidden_why; MCP job_help: hidden_settings):
# a plain sentence, the evidence in the comment beside it
_PREFERRED_VIEW = ("Hidden from the form: the preferred-orientation options did not bring the map closer to the truth "
                   "on sets with a known answer. ")      # (synthetic sets: docs/preferred-orientation.md)
HIDDEN_SETTINGS = {
    "Class2D": {
        "poses_from": "Hidden from the form: filled when the job is made, with the 3D job chosen as the particles, so "
                      "that a selection of the classes keeps that job's 3D poses.",
    },
    "Structor": {
        "mpnn": "Hidden from the form: the residue-type network's weights are not part of this version.",
    },
    "Refine3D": {
        "rebalance": _PREFERRED_VIEW + "It can make the resolution look better while the map gets worse.",
        # (in a refinement, 0.5: cFAR 0.31 -> 0.51, the map's cc with the truth 0.889 -> 0.871)
        "anti_trap": _PREFERRED_VIEW + "It can move poses away from a real preferred view.",
        # (> 10 deg off the truth 0.22 % -> 6-10 %)
        "anisotropic_sharpen": "Hidden from the form: the directional filter did not improve the map against the "
                               "truth.",
        "noise_start": "Hidden from the form: it did not improve the map, and with few global iterations it can make "
                       "it worse.",
        # (beta-gal -0.0008, HCN1 -0.0028 map-model FSC; one global iteration lost 0.034 on HCN1, 3 of 3 seeds)
    },
    "LocalRefine": {
        "noise_start": "Hidden from the form: it did not improve the map in 3D refinement.",
        # (beta-gal -0.0008, HCN1 -0.0028 map-model FSC in Refine3D; not measured in focused refinement)
    },
    "Reconstruct": {
        "reweight": _PREFERRED_VIEW + "At the true poses it made the map worse.",     # (cc with the truth 0.958 -> 0.951)
        "reweight_gamma": _PREFERRED_VIEW + "The strength of the reweighting above.",
    },
    "Modes3D": {
        "reg_lambda": "Hidden from the form: not used by the covariance fit.",
    },
    "Polish": {
        "cache_gb": "Hidden from the form: caching the frame cuts is slower than reading the movies again.",
        # (GLP-1R 78 + 62 s for about 45 s saved; beta-gal 400 vs 336 s; the cached particles differed by float16
        # rounding)
        "bayes_refit_weights": "Hidden from the form: it did not change the map, its per-frame weights are noisier and "
                               "the movies are read once more.",     # (beta-gal tutorial map-model 0.7231 vs 0.7228)
    },
    "DensityModify": {
        "extend_to": "Hidden from the form: it improves some maps and makes others worse.",
        # (0.7 / 0.1 lost 0.009 map-model FSC on beta-gal and gained on the other three cases; other weights lost up
        # to 0.061)
        "extend_weight": "Hidden from the form with extend_to, the setting it weights.",
        "cv_split": "Hidden from the form: the uncross-validated estimate shows no bias to remove.",
        # (6 phantoms: cross-validated minus true FSC +0.0049 vs +0.0046 without; beta-gal 2.553 vs 2.569 A)
    },
    "CtfRefine": {
        "optics_apply": "Hidden from the form: threshold applies optics a held-out half set may not confirm; heldout "
                        "is the default.",               # (the in-sample rule of jobs made before the held-out test)
        "optics_min_gain_pct": "Hidden from the form with optics_apply threshold, the only rule that reads it.",
        "optics_heldout_test": "Hidden from the form: normal passes more false gains with few micrographs than its "
                               "nominal rate; t is the default.",
        # (the reading of jobs made before settings version 3; with 10 micrographs 5.5 x the nominal false-positive
        # rate)
    },
    "Denoise": {
        "tta": "Hidden from the form: a very small gain for several times the run time.",
        # (+0.02 to 0.03 dB held out on T20S / beta-gal at 8 x the time)
    },
    "MultiBody": {
        "particle_scale": "Hidden from the form: not validated on real multi-body data.",
        # (simulated hinge: r 0.979 vs 0.980, median error 1.49 vs 1.46 deg)
        "ref_denmod": "Hidden from the form: not validated on real multi-body data; it can turn a reference into a "
                      "map that is not a protein map.",  # (simulated hinge, forced on at 12 A: r 0.49)
        "ref_denmod_from_a": "Hidden from the form with ref_denmod, the setting it tunes.",
        "ref_denmod_strength": "Hidden from the form with ref_denmod, the setting it tunes.",
    },
    "TomoPick": {
        "tophat": "Hidden from the form: the score peaks are several voxels wide, and the cut-off loses particles.",
        # (EMPIAR-10988 ribosomes, 20 A voxels: erfc alone F1 0.73, with the tophat cut-off 0.13)
        "phase_random_template": "Hidden from the form: it lowered the picking accuracy and doubles the run time.",
        # (EMPIAR-10988 best F1 0.57 vs 0.73 without it, at 2 x the time)
    },
    "Sharpen": {
        "anisotropic": "Hidden from the form: the directional filter did not improve the map against the truth.",
        # (normalised error 0.0110 to 0.0119 at B -100 A^2)
        "pocs": "Hidden from the form: the missing-cone fill raises the half-map FSC by construction and can "
                "overstate the resolution while the map gets worse.",
        # (synthetic 30 deg cone: 7.7 A reported instead of 10.7 A, the map against the truth worse)
        "pocs_iters": "Hidden from the form with the missing-cone fill (pocs).",
        "pocs_cone_angle": "Hidden from the form with the missing-cone fill (pocs).",
    },
}
# choices left out of a setting's list on the form: {type: {setting: {value: why}}}, each
# a plain sentence, its record in the comment. coerce, the API and MCP still take them; a copied job holding one shows
# it, marked (dash.js)
HIDDEN_CHOICES = {
    "MotionCtf": {"patch_ctf": {"apply": "Hidden from the list: applying every plane moves the defocus away from the "
                                         "refined one; auto applies the tilted ones."}},
    # (against CtfRefine's defocus: HCN1 significant planes under 5 deg 60-66 -> 74-93 A; flat INX-6 / beta-gal every
    # plane worse)
    "RefitCtf": {"patch_ctf": {"apply": "Hidden from the list: applying every plane moves the defocus away from the "
                                        "refined one; auto applies the tilted ones."}},     # (as MotionCtf's)
    "DeepPick": {"start": {"picker": "Hidden from the list: fine-tuning the picker's network lowered the picking "
                                     "accuracy."},
                 # (AP 10017 0.802 -> 0.755, HCN1 0.814 -> 0.806, one more 0.738 -> 0.734)
                 "pick_on": {"denoised": "Hidden from the list: the network picks worse on denoised micrographs."}},
                 # (the general model worse on 4 of 5 sets, a network retrained on them worse on 2)
    "TemplateMatch": {"mode": {"sieve": "Hidden from the list: it merges overlapping particles and loses sites; fast "
                                        "replaces it."}},
    # (5,991 picks, 56 % of cisTEM's)
    "TomoPick": {"search": {"legacy": "Hidden from the list: the same scores as exhaustive, several times slower."}},
    # (3-6 x slower)
    "ModelFromSequence": {"order": {"assign": "Hidden from the list: places fewer fragments, not more correct ones.",
                                    "sequential": "Hidden from the list: for comparison only; best first and joint "
                                                  "place more."}},     # (every benchmark)
    "Refine3D": {"local_reg_gain": {"hard": "Hidden from the list: slower than the Wiener gain, and the map is not "
                                            "better."}},                # (map-model 0.608 vs 0.612)
    "LocalRefine": {"local_reg_gain": {"hard": "Hidden from the list: slower than the Wiener gain, and the map is "
                                               "not better."}},         # (in 3D refinement; not measured here)
}
FALLBACK_GROUP = "Utilities"

# maturity of each job type:
#   experimental  runs; tested on one or two data sets, or not scored against an independent reference
#   alpha         at least three public data sets of different kinds, scored against a deposited model or map; a wrong
#                 result carries a warning; records in the repository
#   beta          the panel's full coverage (16 entries, 8 categories, 2 seeds) at or above the leading program by a
#                 rule fixed before the runs, in the nightly regression run, CI green on Linux, Windows and macOS
# Every registered type is listed explicitly (tests/test_uimeta.py checks it), so a new type never becomes alpha by
# default; the alpha default in maturity() is only a safety net. The text says what the level rests on; the dashboard
# shows it on the New job list (experimental only) and on the type's form.
EXPERIMENTAL_WHY = {
    "models": "Measured on 19 EMDB entries at 2.0-4.5 Å, of seven kinds of sample, and scored against their deposited "
              "models. Fit model into map placed the whole model correctly in 35 of 38 runs (each entry in both hands) "
              "and placed 77 % of the deposited copies; two jobs placed a wrong copy of a chain without a warning. Of "
              "the fragments that Model from sequence placed, 103 of 113 lay within 3 Å C-alpha RMSD of a deposited "
              "chain. The ligand, unexplained-density and interface reports have not been benchmarked, and O-linked "
              "glycans have not been tested.",
    "tomo": "Tomography is measured on the RELION 5 tutorial data (HIV-1 CA, EMPIAR-10164: 3.37 Å from the movies with the "
            "defaults against RELION 5's 3.32 Å, both by RELION's shell rule in the same mask) and on in-situ ribosomes "
            "(EMPIAR-10988); a second data set scored against RELION is missing.",
    "helical": "Helical processing has been tested on four public data sets: tobacco mosaic virus (EMPIAR-13339), "
               "MAVS filaments (EMPIAR-10031), a type IVb pilus (EMPIAR-13411) and tau filaments (EMPIAR-10230). A refinement from a featureless start "
               "can converge to a wrong map that reports the same resolution, so check the map against a known "
               "structure or the layer lines. On the tau filaments, multi-model refinement placed 68.7 % of the "
               "filaments (60.0 % of the segments) in their deposited class; RELION 4 placed 86.2 % (72.3 %).",
    "statepathway": "Populations, free energies and barriers are not yet calibrated: on two or three coordinates the noise "
                    "is deconvolved axis by axis, and the rate of false states and the coverage of the error bars have "
                    "not been measured. Read states and barriers as leads and check them with a 3D classification at "
                    "fixed poses.",
    "multibody": "On EMPIAR-10180 the most mobile body stays below the consensus map by half-map FSC between 8 and 20 Å.",
}
MATURITY = {
    # alpha: the level of the release as a whole (ALPHA_WHY); every registered type is listed (tests/test_uimeta.py)
    **{t: ("alpha", None) for t in ("AttributeGains", "BestMicrographs", "Class2D", "Class3D", "ClassAverages",
               "CtfRefine", "Curate", "DeepPick", "Denoise", "DensityModify", "DownloadEMPIAR", "ExportParticles",
               "ExportPicks", "Extract", "HeteroRefine", "Import", "ImportMap", "ImportMicrographs",
               "ImportParticles", "ImportPicks", "MergePicks", "InitialModel", "LocalRefine", "ManualPick", "MapScore",
               "MicrographSubset",
               "MaskCreate", "ModeMaps", "ModelMap", "ModelMorph", "ModelValidate", "Modes3D", "MotionCtf",
               "ParticleCurve", "ParticleSets", "Pick", "Polish", "Projections", "RebalanceViews", "Reconstruct",
               "Refine3D", "RefineChain", "RefineModel", "RefitCtf", "ReviewPicks", "Select", "Sharpen", "Sieve", "SimulateParticles",
               "Starred", "SubParticles", "Subtract", "SymExpand", "SymmetryHint", "TemplateMatch", "VolumeTools")},
    **{t: ("experimental", "models") for t in ("FitModel", "ModelFromSequence", "Structor", "LigandReport", "LigandRestraints", "UnexplainedDensity",
                                               "Interfaces")},
    **{t: ("experimental", "tomo") for t in ("TomoImport", "TomoMotionCtf", "TomoAlign", "TomoReconstruct", "TomoPick",
                                             "TomoExtract", "TomoReconstructParticle", "TomoRefine3D", "TomoCtfRefine",
                                             "TomoPolish", "TomoClass3D", "MembraneSegment", "TomoDewedge",
                                             "TomoImportDynamo", "DownloadCZPortal", "TomoCropSubvolumes", "SubtomoRefine",
                                             "TomoExportDynamo", "TomoExportWarp", "TomoHandPick", "PlaceMolecules")},
    **{t: ("experimental", "helical") for t in ("FilamentPick", "FilamentNet", "HelicalSymmetry", "HelicalIndex",
                                                "HelicalScan", "HelicalSearch", "AmyloidInitialModel")},
    "MultiBody": ("experimental", "multibody"),
    # Experimental until the per-particle noise model and the calibration (false-state rate,
    # interval coverage) are measured
    "StatePathway": ("experimental", "statepathway"),
}
LEVELS = ("experimental", "alpha", "beta")
ALPHA_WHY = ("Alpha, the level of the release as a whole: tested on public data sets of several kinds; check a "
             "result against an independent reference (a deposited model or map) before relying on it.")


def maturity(t: str) -> tuple:
    """(level, what it rests on) of job type t (MATURITY, which lists every registered type; a catalogued type not
    listed would be alpha - a safety net only -, a type outside the catalogue experimental)."""
    if t not in MATURITY and t not in TYPES:
        return "experimental", "Not in the catalogue of job types this release measures."
    lv, key = MATURITY.get(t, ("alpha", None))
    return lv, (EXPERIMENTAL_WHY[key] if key else ALPHA_WHY)



# display names of job types that are not made from the New job form (made by the dashboard itself)
EXTRA_NAMES = {}


# words FitModel's morph still takes from when it was a switch (modelfit.morph_mode): accepted by coerce, not offered
SWITCH_WORDS = ("", "true", "false", "yes", "no", "on", "0", "1", "none")


# Pick blob_shape: auto, every picking.BLOB_SHAPES entry by a plain name, the plain disk, LoG (tests/test_blob_shapes.py
# checks the list against picking.BLOB_SHAPES; a shape missing here is refused by jobspec.coerce - before this list held
# them, a job could vote itself to "disk 0.4" but a user could not ask for "disk 0.6")
BLOB_SHAPE_CHOICES = [["auto", "Automatic (the first micrographs choose)"],
                      ["disk 1.0", "Disk, the full diameter"], ["disk 0.8", "Disk, 0.8 x the diameter"],
                      ["disk 0.6", "Disk, 0.6 x the diameter"], ["disk 0.4", "Disk, 0.4 x the diameter"],
                      ["ring 0.75", "Ring, 0.75 x the diameter across"], ["ring 0.5", "Ring, 0.5 x the diameter across"],
                      ["disk", "Plain disk (negative stain)"], ["log", "log (Laplacian of Gaussian)"]]


def F(label, help, level="advanced", section="", choices=None, free=False, job_types=None, step=None, accepts=None,
      bounds=None):
    d = dict(label=label, help=help, level=level, section=section)
    if bounds is not None:                # a number setting's range (lo, hi[, lo_open, hi_open]; None: unbounded) -
        d["bounds"] = list(bounds)        # jobspec.coerce refuses values outside (jobspec.bounds_of)
    if accepts:                           # other words coerce takes for a fixed-choice text setting (jobspec._choice)
        d["accepts"] = list(accepts)
    if step is not None:                  # a number field's arrow step (any value can still be typed)
        d["step"] = step
    if choices is not None:
        d["choices"] = [list(c) for c in choices]
    if free:
        d["free"] = True
    if job_types:
        d["job_types"] = list(job_types)
    return d


# the other spellings ewald.mode reads (0 / 1 / -1 of jobs made before "both", "+", "positive", ...): taken, not offered
EWALD_WORDS = ("", "0", "1", "1.0", "-1.0", "+", "-", "none", "no", "false", "flat", "positive", "pos", "plus",
               "negative", "neg", "minus", "reverse")
EWALD_BOTH = ("best", "choose")


def EWALD(section, both="the iterations flat, the last reconstruction made flat, +1 and -1 and the best kept by "
                         "the corrected masked FSC in the top band"):
    """The `ewald` setting of the 3D jobs (ewald.py)."""
    # (TMV, helical: 2.333 -> 2.318 A with +1, 2.428 A with -1)
    return F("Ewald sphere correction", "Corrects the curvature of the Ewald sphere: each image goes into the map as "
                                        "its two side bands on the sphere (Russo & Henderson 2018; RELION's --ewald). "
                                        "Matters for thick particles at high resolution (finer than about "
                                        "sqrt(2 λ D): 2.7 Å for a 180 Å particle at 300 kV). "
                                        "The right sign follows the map's hand and the wrong one is worse "
                                        f"than none. Both: {both}. From the CTF refinement: the sign a CTF refinement "
                                        "behind the particles measured, else off.", section=section,
             choices=[["off", "Off"], ["+1", "+1"], ["-1", "-1"], ["both", "Both: keep the better sign"],
                      ["auto", "From the CTF refinement"]], accepts=EWALD_WORDS + EWALD_BOTH)


def B(label, help, **kw):
    return F(label, help, level="basic", **kw)


def I(label, help):
    return dict(label=label, help=help)


# ------------------------------------------------------------------------------------- settings used by many jobs
SYM_CHOICES = [["C1", "C1 (none)"], ["C2", "C2"], ["C3", "C3"], ["C4", "C4"], ["C5", "C5"], ["C6", "C6"],
               ["C7", "C7"], ["C8", "C8"], ["D2", "D2"], ["D3", "D3"], ["D4", "D4"], ["D7", "D7"],
               ["T", "T (tetrahedral)"], ["O", "O (octahedral)"], ["I", "I (icosahedral)"]]


def SYM(help="Point-group symmetry imposed on the map: C1 (none), Cn, Dn, T, O or I. It is applied only when you state it; "
             "the job's scores show how well the chosen symmetry holds.", level="basic", section=""):
    return F("Symmetry", help, level=level, section=section, choices=SYM_CHOICES, free=True)


GPU_HELP = ("One free GPU by default, the idle ones first: the most free memory. Several GPUs split the work of a large "
            "job, but the job waits until that many are free. A named GPU: the job waits for it.")


def GPUS(multi=True, section="Performance"):
    if multi:
        return F("GPUs", GPU_HELP, section=section, free=True,
                 choices=[["auto", "One free GPU"], ["any:2", "Two free GPUs"], ["all", "All free GPUs"]])
    return F("GPU", "One free GPU, the idle ones first: the most free memory. A named GPU: the job waits for it.",
             section=section, choices=[["auto", "One free GPU"]], free=True)


SHARED_GPU_HELP = ("One free GPU by default. Several (two, all free ones, or numbers such as 0,2): one worker per GPU, "
                   "the movies, micrographs or tilt series shared among them, the results the same as on one GPU - for "
                   "large sets; on a cluster lane the job asks the cluster for that many GPUs on one node; "
                   "the job waits until that many are free. A movie chain (Motion & CTF -> Pick -> Extract queued "
                   "together) runs on its first job's GPUs.")


def GPUS_SHARED(section="Performance"):
    """The gpus field of a job that shares its movies / micrographs among GPUs (scheduler.SHARED_GPU)."""
    return F("GPUs", SHARED_GPU_HELP, section=section, free=True,
             choices=[["auto", "One free GPU"], ["any:2", "Two free GPUs"], ["all", "All free GPUs"]])


SEED = F("Random seed", "Seed of the random choices (starting values, subsets). Change it to repeat the job with "
                        "different random starts.", section="Other")
DTYPE_CHOICES = [["float16", "16-bit (half the disk space)"], ["float32", "32-bit"]]
# Particle stacks on disk: a job's particle_format and, for MRC, its dtype as ONE choice on the form (web/stackfmt.js;
# both params stored as before). Sizes vs 16-bit (float16, IEEE half: MRC mode 12) MRC and "maps the same": measured,
# docs/guide-shared.md "Particle image format" (CB1 2.60x, beta-gal 2.59x, HCN1 2.60x, stain 2.25x; FSC within the
# run-to-run spread on 4 sets); particlestore.DESCRIBE holds the same titles for Project > Compute & storage.
STACK_TITLES = {"int8-zstd": "Compact, int8 + zstd", "int8": "Compact, int8", "mrcs": "MRC, 16-bit",
                "mrcs:float32": "MRC, 32-bit"}
_COMPACT_NOTE = "Export particles writes MRC stacks from them for RELION, cryoSPARC and other programs."
STACK_OPTIONS = [   # format, dtype ("" = not MRC: dtype unused), title, detail (after the title), note (below the choice)
    dict(format="project", dtype="", title="As the project", detail="",
         note="The project's format, set in Project > Compute & storage."),
    dict(format="int8-zstd", dtype="", title=STACK_TITLES["int8-zstd"],
         detail="smallest, about 2.6x smaller than 16-bit MRC (2.25x on negative stain)",
         note="Read by Celeris, and by numpy with a zstd library. " + _COMPACT_NOTE),
    dict(format="int8", dtype="", title=STACK_TITLES["int8"], detail="2x smaller than 16-bit MRC",
         note="Read by Celeris and numpy. " + _COMPACT_NOTE),
    dict(format="mrcs", dtype="float16", title=STACK_TITLES["mrcs"] + " (float16)", detail="read by every program",
         note="Read by RELION, cryoSPARC and every other program."),
    dict(format="mrcs", dtype="float32", title=STACK_TITLES["mrcs:float32"] + " (float32)",
         detail="twice the size of 16-bit",
         note="Read by every program, including older versions that do not read 16-bit MRC."),
]
PARTICLE_FORMAT_CHOICES = [["project", "As the project"], ["int8-zstd", "Compact, int8 + zstd"],
                           ["int8", "Compact, int8"], ["mrcs", "MRC"]]


def PARTICLE_FORMAT(what="the particle stacks", dtype=True, section="Output", extra=""):
    """particle_format of a job that writes particle stacks. dtype: the job also has a dtype setting (MRC precision),
    chosen in the same control (MRC_PRECISION); without one its MRC stacks are 16-bit."""
    opts = [o for o in STACK_OPTIONS if dtype or o["dtype"] != "float32"]
    # (the compact formats gave the same maps as 16-bit MRC within run-to-run noise on four data sets)
    f = F("Particle stacks on disk", f"How {what} are stored. The compact formats give the same maps as 16-bit MRC."
          + (" " + extra if extra else ""), section=section,
          choices=PARTICLE_FORMAT_CHOICES if dtype else [c if c[0] != "mrcs" else ["mrcs", "MRC, 16-bit"]
                                                         for c in PARTICLE_FORMAT_CHOICES])
    f["stack_options"] = [dict(o) for o in opts]
    return f


def MRC_PRECISION(what="the particle stacks"):
    """dtype of a job with PARTICLE_FORMAT: shown on the form inside Particle stacks on disk (part_of), not as a row."""
    f = F("MRC precision", f"16-bit (float16) or 32-bit (float32) MRC for {what}; unused by the compact formats. On "
          "the form it is part of Particle stacks on disk.", section="Output", choices=DTYPE_CHOICES)
    f["part_of"] = "particle_format"
    return f


MASK3D_CHOICES = [["auto", "Automatic, updated every iteration"], ["static", "Automatic, made once from the start map"],
                  ["none", "None (soft sphere only)"]]
CLASSES = B("Use only classes", "When the poses come from a HeteroRefine or Class3D job: only the particles of these "
                                "classes (1-based numbers, e.g. \"1, 3\"). Empty: all particles.")
DIAM_3D = F("Particle diameter (Å)", "Diameter of the soft spherical mask on the particle images. 0: from the "
                                    "particle size given at extraction.", section="Masking")
MAXRES = F("Highest resolution loaded (Å)", "Finest resolution of the particle images loaded into memory. 0: Nyquist "
                                           "of the particles. Set a coarser value to save memory and time on big "
                                           "boxes.", section="Resolution")
NLOCAL = F("Local search width", "Half-width of the local angular search around each particle's current pose, in "
                                 "angular steps: (2n + 1) steps per rotation axis. Larger searches further but is "
                                 "slower.", section="Alignment")
DROP = F("Discard worst-fitting fraction", "Share of the particles that fit their map worst left out of each "
                                          "reconstruction (0.1 = 10 %). 0 keeps every particle.", section="Alignment")
SAVE_ITERS = F("Save per-iteration statistics", "Keep every iteration's FSC curves and each particle's angle / shift "
                                                "change and fit per iteration, to check convergence and find particles "
                                                "that keep jumping.", section="Diagnostics")
SHARPEN = {
    "sharpen": F("Sharpen final map", "Sharpen the final half maps with this job's own mask (B-factor, masked FSC), "
                                      "as a separate Sharpen job would. Takes seconds.", section="Sharpening"),
    "local_res": F("Local resolution", "With sharpening: also compute the local resolution map.", section="Sharpening"),
    "mtf": F("Detector MTF file", "Detector MTF (RELION .star, e.g. mtf_k2_300kV.star from relion/data/) used "
                                  "when sharpening. Empty: no MTF correction. auto: the detector from the movies and "
                                  "RELION's curve from a RELION installation (none if not found); ideal: an ideal "
                                  "counting detector (upper bound).", section="Sharpening",
             choices=[["", "None"], ["auto", "Automatic"], ["ideal", "Ideal counting detector"]], free=True),
    "mtf_apix": F("MTF pixel size (Å)", "Pixel size the MTF file refers to (the detector's physical pixel, before "
                                       "binning). 0: the map's pixel size.", section="Sharpening"),
}
P_PARTICLES = I("Particles", "The particles and their alignments: a refinement or 3D classification (its particles "
                             "with their poses, half sets and classes; one class of it if you open its card), an "
                             "extraction or selection (no poses unless a 3D job made it), or a job that made new "
                             "particle images (Polish, CTF refinement: with the poses of their refinement; Subtract), "
                             "or a symmetry expansion.")
P_POSES = I("Poses from", "Other poses than the particles job's own: the job whose orientations and shifts are used, "
                          "matched to the particles by particle ID. Empty: the particles job's poses.")
P_REFERENCE = I("Reference map", "The starting map: any job with a map (a refinement, a class, a sharpened, "
                                  "density-modified or imported map). Empty: the map of the job the poses come from.")
P_REFINE = I("Refinement", "The 3D refinement (or local refinement, a class of a multi-model refinement or 3D "
                           "classification, ab initio) whose particles, poses and half maps are used.")
P_MASK = I("Mask", "A Create mask job (or an imported map's mask).")
# job-number mask settings: the jobs whose mask they take - MaskCreate, an imported map's, and every refinement /
# sharpening that wrote the mask it used (jobinputs_core.MASK_WRITERS)
from .jobinputs_core import MASK_WRITERS       # noqa: E402  (the one list: no copy to fall behind)
MASK_JOBS = ("MaskCreate", "ImportMap") + MASK_WRITERS
MAP_JOBS = ("InitialModel", "Refine3D", "LocalRefine", "HeteroRefine", "Class3D", "ModeMaps", "Sharpen",
            "DensityModify", "VolumeTools", "MultiBody", "TemplateMatch", "ImportMap", "HelicalSearch", "HelicalSymmetry",
            "TomoReconstructParticle", "TomoRefine3D", "Reconstruct", "Sieve", "ModelMap", "StatePathway",
            "SubParticles", "TomoClass3D", "AmyloidInitialModel", "SubtomoRefine")   # job-number map settings (suggestions; the map
# inputs themselves take every job holding a map: jobinputs.HOLDS; tests/test_map_inputs.py keeps this list complete)

# ------------------------------------------------------------------------------------------------- the job types
TYPES: dict[str, dict] = {}

TYPES["Import"] = dict(
    name="Import movies",
    blurb="Registers the raw movies - or single-image micrographs - with the project; the files stay where they are "
          "and are not copied.",
    needs="A folder or file pattern with the movies (.tif, .tiff, .mrc, .mrcs, .eer) or micrographs (one image per "
          "file: motion correction then only applies the gain).",
    typical="The first job of a project; then Motion correction & CTF.",
    inputs={},
    fields={
        "movies": B("Movies", "A folder (every .tif / .tiff / .mrc / .mrcs / .eer file in it and its sub-folders) or a "
                              "file pattern such as /data/session1/**/*.tif. Gain and defect files are skipped; "
                              "Windows paths work."),
        "root": F("Base folder for names", "The folder whose sub-folders are kept in the output file names. Empty: the "
                                           "movies' common parent folder.", section="Output"),
        "beam_tilt_groups": F("Beam-tilt groups", "Which movies share a beam tilt (multi-shot / image-shift collection): "
                                                  "CTF refinement fits beam tilt per group and exports write them as "
                                                  "optics groups. Automatic: a RELION file's groups when one is given, "
                                                  "else EPU's file names (the third number of FoilHole_…_Data_…_…, as "
                                                  "EPU_beamtiltclasses), else clusters of the beam shifts in the EPU "
                                                  ".xml / SerialEM .mdoc files, else one group. The page shows the "
                                                  "beam-shift positions coloured by group.", section="Optics groups",
                              choices=[["auto", "Automatic"], ["epu_name", "EPU file names"],
                                       ["beam_shift", "Beam shifts (.xml / .mdoc), clustered"],
                                       ["relion", "From a RELION .star"], ["none", "One group"]]),
        "n_beam_tilt_groups": F("Number of beam-shift groups", "With beam shifts: how many groups to cluster them "
                                                               "into. 0: found from the data (one per position of the "
                                                               "shot pattern).", section="Optics groups"),
        "optics_star": F("RELION optics groups file", "A RELION movies.star, micrographs.star or particles.star whose "
                                                      "optics groups (or older beam-tilt classes) become the groups, "
                                                      "matched to the movies by file name. Beam tilt RELION fitted "
                                                      "there starts the CTF refinement's fit.", section="Optics groups",
                         free=True),
    })

TYPES["MotionCtf"] = dict(
    name="Motion correction & CTF",
    blurb="Aligns the movie frames (whole-frame and local motion), applies dose weighting and fits the CTF of every "
          "micrograph.",
    needs="Movies from Import movies.",
    typical="Right after Import movies; then Curate micrographs or Pick particles.",
    inputs={"movies": I("Movies", "The Import movies job.")},
    fields={
        "apix": B("Pixel size (Å)", "Pixel size of the movies as recorded. For super-resolution movies give the "
                                    "super-resolution pixel size and set binning to 2."),
        "dose_total": B("Total dose (e⁻/Å²)", "Total electron dose over all frames of a movie; used for dose "
                                              "weighting. 0 for single images (micrographs): nothing is "
                                              "dose-weighted."),
        "bin": B("Binning", "Fourier binning of the frames: 1 keeps the pixel size, 2 turns super-resolution movies "
                            "into physical pixels."),
        "gain": B("Gain reference", "Path of the gain reference file (.mrc / .tif). Its orientation is checked "
                                    "against the movies automatically. Empty: the movies are already gain-corrected. "
                                    "Falcon .gain files work; whether the gain multiplies or divides the frames, and a "
                                    "gain at half the frame size (EER upsampling 2), is detected automatically. "
                                    "\"estimate\": the gain is estimated from the movies themselves (a sample spread "
                                    "over the session, one gain per frame size and per stretch between re-gains; the "
                                    "gain card shows it and its precision). Every run checks the movies for a fixed "
                                    "detector pattern with the gain it uses and warns when they look uncorrected or the "
                                    "gain leaves a pattern. \"none\" (exactly, in lower case): no gain at all, for a quick run on a slow GPU - no "
                                    "gain applied (also not a gain file found beside the movies), no orientation search, "
                                    "no fixed-pattern check and no gain defect report; motion correction, dose weighting "
                                    "and the CTF fit as usual, and Polish of these micrographs reads the movies without "
                                    "a gain too. The job's summary says the gain was off.",
                  choices=[["", "Empty (movies already gain-corrected)"], ["estimate", "Estimate from the movies"],
                           ["none", "No gain (quick run: no gain, no orientation search, no fixed-pattern check)"]],
                  free=True),
        "gain_movies": F("Gain estimate: movies", "With gain estimate: how many movies the estimate reads, spread "
                                                  "evenly over the session (more if they hold too few electrons per "
                                                  "pixel together; all if there are fewer).", section="Gain"),
        "gain_base": F("Gain estimate: correct this gain", "With gain estimate: a gain reference the estimate corrects "
                                                           "(a stale gain that leaves a residual pattern). The movies are "
                                                           "multiplied by it first; the gain used is it times the "
                                                           "estimated correction. Empty: the whole gain is estimated.",
                       section="Gain", free=True),
        "kv": B("Voltage (kV)", "Acceleration voltage of the microscope."),
        "cs_mm": B("Spherical aberration (mm)", "Spherical aberration (Cs) of the objective lens."),
        "stain": B("Negative stain", "The sample is negatively stained: the jobs after this one start from stain "
                                     "defaults (particles brighter than the background, no CTF-fit limit when "
                                     "curating, classes chosen by you). See the negative-stain guide."),
        "ctf": B("CTF correction", "Fit and correct (cryo-EM): the CTF of every micrograph is fitted and every "
                                   "particle job corrects for it. Phase flip only: fitted, but particle jobs only "
                                   "flip the phases (no amplitude correction) - for stain or low resolution. None: "
                                   "no CTF at all (stain without usable Thon rings): nothing fitted, the images are "
                                   "used as they are.",
                   choices=[["fit", "Fit and correct"], ["flip", "Phase flip only"], ["none", "None"]]),
        "amp_contrast": F("Amplitude contrast", "Fraction of amplitude contrast in the CTF model; 0.1 suits most cryo "
                                                "samples (often 0.07-0.1).", section="CTF"),
        "patches": F("Local motion patches", "Grid of patches per side for local (patch) motion correction. 0: "
                                             "whole-frame motion only.", section="Motion"),
        "align_bfactor_final": F("Alignment B-factor, final fraction", "Below 1: the B-factors of the frame "
                                                                   "alignments (whole frame and patches) step down to "
                                                                   "this fraction over the first iterations; 1: fixed.",
                                 section="Motion"),
        "ctf_res_lo_a": F("CTF fit from (Å)", "Low-resolution end of the band the CTF is fitted in.", section="CTF"),
        "ctf_res_hi_a": F("CTF fit to (Å)", "High-resolution end of the fit band. 4.2 Å stops short of the ice ring; "
                                           "for negative stain, where the rings fade by 10-15 Å, end it there. A "
                                           "phase-plate fit holding few rings is fitted again to 3 Å (or 2.2 pixels) "
                                           "whatever this end, and kept only when it holds more rings.",
                           section="CTF"),
        "defocus_min_a": F("Defocus search from (Å)", "Nearest-to-focus defocus the CTF fit tries.", section="CTF"),
        "defocus_max_a": F("Defocus search to (Å)", "Furthest-from-focus defocus the CTF fit tries.", section="CTF"),
        "phase_shift": F("Phase shift", "Automatic fits a phase shift with defocus when the movie metadata state "
                                        "a phase plate. Without that statement the shift stays zero: a plate is never "
                                        "inferred from the images. Choose Fit when a phase plate was used, or Off to "
                                        "keep the shift at zero.", section="CTF",
                         choices=[["auto", "Automatic"], ["fit", "Fit per micrograph"], ["off", "Off"]]),
        "phase_min_deg": F("Phase shift from (°)", "Smallest phase shift the fit tries (phase plate on).",
                           section="CTF"),
        "phase_max_deg": F("Phase shift to (°)", "Both bounds must lie within 0–180°. The power repeats after "
                                                "180° with the opposite CTF sign. A fit within 10° of either "
                                                "endpoint warns and repeats the fit with zero shift.", section="CTF"),
        "patch_ctf": F("Local defocus (ice tilt)",
                       "Fits a defocus plane across each micrograph from a grid of regions. Automatic gives particles "
                       "their local defocus only when the ice is clearly tilted (5° or more, e.g. tilted collection); "
                       "on flat ice CTF refinement measures defocus better.", section="CTF",
                       choices=[["auto", "Automatic (apply only for a clear tilt)"], ["apply", "Always apply"],
                                ["measure", "Measure only"], ["off", "Off"]]),
        "junk_mask": F("Region map (junk masking)",
                       # (in tests masking the CTF fit was no closer to the refined defocus and fitted to coarser
                       # resolution)
                       "Automatic: on cryo-EM data a map of each micrograph's regions (ice, support film, thick ice / "
                       "carbon, edges, contamination) is made once here and kept; Pick's region filter and Extract's "
                       "junk columns use it, and the micrograph panel shows the ice area. Also mask the CTF fit: leave "
                       "carbon, edges and contamination out of the CTF fit, the local defocus and the ice measures; "
                       "not the default, as it fits the CTF to a coarser resolution. Off on negative "
                       "stain.", section="CTF",
                       choices=[["auto", "Automatic (keep the map)"], ["map", "Keep the map"],
                                ["on", "Keep the map and mask the CTF fit"], ["off", "Off"]]),
        "patch_ctf_grid": F("Local defocus regions per side", "Number of regions per side for the local defocus "
                                                              "fit.", section="CTF"),
        "sample_tilt": F("Sample tilt (lamellae)", "Also measure each micrograph's sample tilt (angle and axis) "
                                                   "from how its defocus changes across it, and an upper bound on "
                                                   "the sample's thickness from where its Thon rings fade, as "
                                                   "CTFFIND5 does. The bound is not a thickness measurement: the "
                                                   "sample is at most that thick. A few seconds per micrograph.",
                         section="CTF"),
        "steep_planes": F("Local defocus steeper than 30°",
                          "A single micrograph's plane steeper than 30° is not believed. On a tilted collection - most "
                          "micrographs read a steep plane with the same tilt and direction, each measured on at least "
                          "7 regions - the agreeing planes are given to the particles. Off: never.", section="CTF",
                          choices=[["tilted", "When the collection is tilted"], ["off", "Off"]]),
        "keep_halves": F("Keep even / odd sums of", "The dose-weighted sums of the even and of the odd frames of the "
                                                    "first this many micrographs are kept (binned to 2 Å, about a "
                                                    "third of a micrograph's file each): a Denoise job trains on them. "
                                                    "-1: every micrograph; 0: none (Denoise then reads its training "
                                                    "movies again).", section="Output"),
        "ice_mfp_a": F("Ice: electron mean free path (Å)",
                       "The ice thickness shown per micrograph comes from the electrons it lost compared with the "
                       "brightest micrographs: thickness = this length × ln(brightest / this exposure). 1770 Å suits "
                       "300 kV with an energy filter (published values for a Krios with a 15 eV slit and a 100 µm "
                       "aperture); without an energy filter far fewer electrons are lost and the numbers come out "
                       "about 19× too small (a mean free path of 33,290 Å, Rice et al. 2018). 0: not shown.", section="CTF"),
        "flip_y": F("Flip frames in y (RELION convention)",
                    "Mirror the frames in y after reading. RELION reads TIFF movies y-flipped; turn this on to get "
                    "RELION's micrographs, coordinates, astigmatism angles and map hand. The gain is oriented to the "
                    "flipped frames.", section="Input"),
        "mode": F("Speed mode", "Default: Fourier binning, patch motion. Laptop: real-space binning, patch motion, one "
                                "decoding worker, for integrated GPUs. Screening: real-space binning, whole-frame motion "
                                "only, for a quick look during collection. Both are fast but keep less high-resolution signal (also in a Polish of "
                                "these movies): for the best map use Default.", section="Input",
                  choices=[["default", "Default"], ["laptop", "Laptop / low power"], ["screen", "Screening"]]),
        "eer_grouping": F("EER frames per fraction", "Falcon 4 / 4i EER movies only: how many of the ~1000 raw frames "
                                                     "are summed into one fraction for motion correction (RELION's EER "
                                                     "grouping; 40 gives ~25 fractions). Give the total dose of all "
                                                     "frames.", section="Input"),
        "eer_upsampling": F("EER upsampling", "EER movies only: 1 uses the detector's pixels (4096 × 4096), 2 the "
                                              "electrons' sub-pixel positions (8192 × 8192; give the pixel size of that "
                                              "grid and set binning to 2).", section="Input",
                            choices=[[1, "1 (4096 × 4096)"], [2, "2 (8192 × 8192)"]]),
        "movie_read": F("Movie reading", "Automatic reads the movies one at a time, whole, when they are on a "
                                         "spinning disk (the decoding processes then work on the bytes in memory), "
                                         "and lets every decoding process read its own movie on SSD, NVMe and network "
                                         "storage. The frames are the same either way; only the speed differs.",
                        section="Input", choices=[["auto", "Automatic"], ["sequential", "One movie at a time"],
                                                  ["parallel", "Each decoder its own movie"]]),
        "first_frame": F("First frame", "Frames before this one are left out of motion correction and the sums "
                                        "(frames counted from 0; EER: fractions). Their dose still counts: the kept "
                                        "frames are dose-weighted from where they start. Polish uses the same "
                                        "frames.", section="Input"),
        "last_frame": F("Last frame", "Last frame kept, counted from 0 and included (EER: fractions); 0 keeps every "
                                      "frame to the end. Total dose stays the dose of all frames of the movie.",
                        section="Input"),
        "dtype": F("Micrograph precision on disk", "16-bit takes half the disk space and is enough for "
                                                   "micrographs; values that do not fit are written in 32-bit "
                                                   "automatically.", section="Output", choices=DTYPE_CHOICES),
        # (compact copies: about 2.6 times smaller than the 16-bit MRC on our micrographs, micstore.py)
        "micrograph_format": F("Micrograph copy for Celeris", "MRC writes the micrographs only as MRC files. Compact "
                                                              "(int8) also writes, beside each MRC, a copy Celeris "
                                                              "reads instead of it while it is valid: several times "
                                                              "smaller than a 16-bit MRC and faster to read from a "
                                                              "network disk. Other programs and exports keep reading "
                                                              "the MRC, which stays. \"project\" uses the project's "
                                                              "setting.", section="Output",
                               choices=[["project", "The project's setting"], ["mrc", "MRC only"],
                                        ["int8", "Compact (int8) copy beside the MRC"]]),
        "figures": F("Control figures", "Which micrographs get a control figure: a sample while the run goes (1, 2, "
                                        "5, 10, 20, 50, then every 100th, plus outliers at the end), all, outliers "
                                        "only, none, or a number N for the first N.", section="Output",
                     choices=[["sample", "Sample"], ["all", "All"], ["outliers", "Outliers"], ["none", "None"]],
                     free=True),
        "gpus": GPUS_SHARED(),
    })

SAME = "Empty: as in the source job (the form fills in its value)."
TYPES["RefitCtf"] = dict(
    name="Refit CTF (keep motion correction)",
    blurb="Fits the CTF of a Motion correction & CTF job's micrographs again with other settings - fit band, defocus "
          "range, Cs, amplitude contrast, local defocus, junk masking - without correcting the motion again: no movie "
          "is read. The result is a new Motion correction & CTF job with the same micrographs and motion values that "
          "every later job (picking, extraction, curation, polishing) takes as it takes the original.",
    needs="A finished (or running) Motion correction & CTF job.",
    typical="When the CTF fits look wrong (fits failed at a search bound, a fit band too wide for the data, a wrong "
            "Cs): before picking, or before extracting again.",
    inputs={"micrographs": I("Micrographs", "The Motion correction & CTF job whose micrographs are fitted again. Its "
                                            "CTF settings fill the form.")},
    fields={
        "ctf": B("CTF correction", "Fit and correct, phase flip only, or none (see Motion correction & CTF). " + SAME,
                 choices=[["", "As the source"], ["fit", "Fit and correct"], ["flip", "Phase flip only"],
                          ["none", "None"]]),
        "ctf_res_lo_a": B("CTF fit from (Å)", "Low-resolution end of the band the CTF is fitted in. " + SAME),
        "ctf_res_hi_a": B("CTF fit to (Å)", "High-resolution end of the fit band: 4.2 Å stops short of the ice ring; "
                                           "end it at 10-15 Å for negative stain or micrographs whose rings fade early. A "
                                           "phase-plate fit holding few rings is fitted again to 3 Å (or 2.2 pixels) "
                                           "whatever this end, and kept only when it holds more rings. " + SAME),
        "defocus_min_a": B("Defocus search from (Å)", "Nearest-to-focus defocus the fit tries. " + SAME),
        "defocus_max_a": B("Defocus search to (Å)", "Furthest-from-focus defocus the fit tries. Fits at a bound of the "
                                                   "range are flagged as failed: widen it when many are. " + SAME),
        "phase_plate": B("Phase plate", "Fit each micrograph's phase-plate shift with its defocus (see Motion "
                                        "correction & CTF). " + SAME,
                         choices=[["", "As the source"], ["auto", "Automatic"], ["off", "Off"], ["fit", "Fit per micrograph"]]),
        "phase_min_deg": F("Phase shift from (°)", "Smallest phase shift the fit tries (phase plate on). " + SAME,
                           section="CTF"),
        "phase_max_deg": F("Phase shift to (°)", "Largest phase shift the fit tries (phase plate on). " + SAME,
                           section="CTF"),
        "cs_mm": B("Spherical aberration (mm)", "Cs of the objective lens in the CTF model. " + SAME),
        "kv": F("Voltage (kV)", "Acceleration voltage in the CTF model (the micrographs keep the dose weighting they "
                                "were made with). " + SAME, section="CTF"),
        "amp_contrast": F("Amplitude contrast", "Fraction of amplitude contrast in the CTF model. " + SAME,
                          section="CTF"),
        "patch_ctf": F("Local defocus (ice tilt)", "A defocus plane per micrograph from a grid of regions (see Motion "
                                                   "correction & CTF). " + SAME, section="CTF",
                       choices=[["", "As the source"], ["auto", "Automatic (apply only for a clear tilt)"],
                                ["apply", "Always apply"], ["measure", "Measure only"], ["off", "Off"]]),
        "patch_ctf_grid": F("Local defocus regions per side", "Regions per side for the local defocus fit. " + SAME,
                            section="CTF"),
        "sample_tilt": F("Sample tilt (lamellae)", "Also measure each micrograph's sample tilt and an upper bound on "
                                                   "its thickness (see Motion correction & CTF). " + SAME,
                         section="CTF", choices=[["", "As the source"], ["true", "On"], ["false", "Off"]]),
        "junk_mask": F("Region map (junk masking)", "Keep the map of each micrograph's regions, and with \"mask the CTF "
                                                    "fit\" leave carbon, edges and contamination out of the fit (see "
                                                    "Motion correction & CTF). " + SAME, section="CTF",
                       choices=[["", "As the source"], ["auto", "Automatic (keep the map)"], ["map", "Keep the map"],
                                ["on", "Keep the map and mask the CTF fit"], ["off", "Off"]]),
        "ice_mfp_a": F("Ice: electron mean free path (Å)", "Length behind the ice thickness shown per micrograph (see "
                                                           "Motion correction & CTF). " + SAME, section="CTF"),
        "figures": F("Control figures", "Which micrographs get a control figure (power spectrum and fit): a sample, "
                                        "all, outliers, none, or a number N for the first N.", section="Output",
                     choices=[["sample", "Sample"], ["all", "All"], ["outliers", "Outliers"], ["none", "None"]],
                     free=True),
        "gpus": GPUS_SHARED(),
    })

TYPES["Curate"] = dict(
    name="Curate micrographs",
    blurb="You go through the micrographs and keep or reject each, with limits on CTF fit, defocus, astigmatism, "
          "motion and ice thickness proposing; only the kept ones are picked.",
    needs="Micrographs from Motion correction & CTF.",
    typical="Optional, between Motion correction & CTF and Pick particles (set it as the picking job's curation).",
    inputs={"micrographs": I("Micrographs", "The Motion correction & CTF job whose micrographs are judged.")},
    fields={
        "mode": B("Who decides", "Review: when the micrographs are there, the job waits for you to go through them "
                                 "(the limits propose) and confirm. Automatic: the limits decide at once - for a "
                                 "pipeline that runs unattended. Micrograph panel: the limits and the micrographs "
                                 "kept or left out by hand on the Motion correction & CTF job's micrograph panel "
                                 "(Every micrograph), read whenever a micrograph is judged - a change there applies at "
                                 "once to the micrographs not picked yet; the limits below are not used (the Live "
                                 "session's micrograph gate).",
                  choices=[["review", "I review them"], ["auto", "Automatic (the limits)"],
                           ["panel", "The micrograph panel (follows its limits)"]]),
        "max_ctf_fit_a": B("Worst CTF fit resolution (Å)", "Reject micrographs whose Thon rings could be fitted only "
                                                         "to worse than this (thick ice, drift, carbon). Fits between "
                                                         "8 Å and this limit are flagged and kept. 0: no limit."),
        "min_defocus_a": B("Minimum defocus (Å)", "Reject micrographs closer to focus than this (little "
                                                 "low-resolution contrast to pick). 0: no limit - micrographs closer "
                                                 "than 3,000 Å are then flagged and kept, not rejected."),
        "max_defocus_a": B("Maximum defocus (Å)", "Reject micrographs further from focus than this."),
        "drop_failed_ctf": B("Leave out failed CTF fits", "Reject micrographs whose CTF fit failed: no Thon rings "
                                                          "agree, or the defocus is at a bound of the search. A fit "
                                                          "that only the two halves' test failed is kept. With CTF flip "
                                                          "such fits are not phase-flipped, and are left out too "
                                                          "(negative stain: kept). Each one left out is listed with "
                                                          "the reason its fit failed. Off on negative stain."),
        "max_astigmatism_a": B("Maximum astigmatism (Å)", "Reject a larger defocus difference between the two CTF "
                                                         "axes. 0: no limit - micrographs over 2,000 Å are then "
                                                         "flagged and kept, not rejected."),
        "min_ctf_score": F("Minimum CTF fit score", "Reject micrographs with a lower CTF fit score. 0: no limit. "
                                                    "Imported micrographs carry the score of the program that fitted "
                                                    "them (another scale); one without a score is never rejected by "
                                                    "it.", section="CTF"),
        "min_phase_shift_deg": F("Minimum phase shift (°)", "Reject smaller fitted or imported phase shifts. "
                                 "Leave blank for no lower limit. A missing shift never rejects a micrograph.", section="CTF"),
        "max_phase_shift_deg": F("Maximum phase shift (°)", "Reject larger fitted or imported phase shifts. "
                                 "Leave blank for no upper limit. A missing shift never rejects a micrograph.", section="CTF"),
        "min_ctf_rings": F("Fewest Thon rings", "Reject micrographs with fewer Thon rings than this in the CTF fit "
                                                "band (close to focus): their defocus is not constrained. 2 rejects "
                                                "what Motion correction & CTF warns about. 0: no limit.",
                           section="CTF"),
        "max_ctf_tilt_deg": F("Maximum ice tilt (°)", "Reject micrographs whose local-defocus plane is steeper "
                                                      "than this (needs local defocus in Motion correction & CTF). "
                                                      "0: no limit.", section="CTF"),
        "min_ice_a": F("Thinnest ice (Å)", "Reject micrographs with thinner ice than this, in Å above the thinnest "
                                          "micrographs of the job (from the electrons each lost; the brightest are "
                                          "often empty or broken holes). 0: no limit.", section="Ice"),
        "max_ice_a": F("Thickest ice (Å)", "Reject micrographs whose ice is thicker than this, in Å above the "
                                          "thinnest micrographs of the job. 0: no limit.", section="Ice"),
        "max_ice_ring": F("Strongest water ring (%)", "Reject micrographs whose vitreous-ice ring at 3.7 Å stands "
                                                      "more than this far above the background (a relative "
                                                      "thickness index; also for micrographs without electron "
                                                      "counts). 0: no limit.", section="Ice"),
        "max_drift_a": F("Maximum total drift (Å)", "Reject micrographs with a longer total drift. 0: no limit, or "
                                                   "automatic with motion outliers on.", section="Motion"),
        "max_local_rms_a": F("Maximum local motion (Å)", "Reject micrographs with a larger local (patch) motion "
                                                        "residual. 0: no limit, or automatic with motion outliers "
                                                        "on.", section="Motion"),
        "motion_outliers": F("Reject motion outliers", "Set the drift and local-motion limits automatically from the "
                                                       "data (median + a number of MADs). Off by default: motion that "
                                                       "costs resolution already shows in the CTF fit.",
                             section="Motion"),
        "outlier_mad": F("Outlier limit (MADs)", "Automatic limits: this many robust standard deviations "
                                                 "(1.4826 × the median absolute deviation) above the median; 5 is about "
                                                 "7.4 median absolute deviations.", section="Motion"),
    })

TYPES["BestMicrographs"] = dict(
    name="Best micrographs",
    blurb="Which micrographs gave the good particles of a refinement: a ranking, the best n as a micrograph set with the "
          "resolution their particles reach (predicted, and measured at fixed poses against random micrographs), which "
          "micrograph features go with many good particles, and a dry run of purging the micrographs that gave "
          "(almost) nothing.",
    needs="A refinement (or one class of a 3D classification, or a Select of one) whose particles came from movies "
          "processed here.",
    typical="On a large dataset after the first good refinement: keep the best few hundred micrographs for picking "
            "again or a quick map, learn which ice / CTF / motion to collect or keep, and free the disk the useless "
            "micrographs take.",
    inputs={"particles": I("Good particles", "The particles that made the map: a refinement (its particles with its "
                                             "poses), one class of it from its card, or a Select of one."),
            "poses": I("Poses from", "The job whose 3D poses are measured, matched by particle ID. Empty: the particles "
                                     "job's own poses."),
            "extracted": I("Extracted particles", "Counted as extracted on each micrograph. Empty: the extraction "
                                                  "behind the good particles."),
            "scores": I("Particle scores", "A Score particles against a map job: its P(real) weighs each particle when "
                                           "ranking by quality.")},
    fields={
        "n_best": F("Micrographs in the set", "The best n micrographs form the set (Pick and the other pickers take it "
                                              "as micrographs). 0: every micrograph with at least the minimum below. "
                                              "The page's slider changes it later.", level="basic"),
        "min_good": F("Fewest good particles", "A micrograph with fewer good particles is never in the set.",
                      level="basic"),
        "rank": F("Rank by", "Good particles on each micrograph, or their quality: the sum of each particle's P(real) "
                             "(with a particle scores job) or its fit to the map as a percentile.", level="basic",
                  choices=[["good", "good particles"], ["quality", "quality (weighted)"]]),
        "classes": CLASSES,
        "measure": F("Measure the resolution", "Reconstruct the best micrographs' particles at the refinement's poses "
                                               "for a ladder of n, beside as many particles from random micrographs "
                                               "(one GPU, about one pass over the particles per ladder). Off: only "
                                               "the prediction.", level="basic", section="Resolution"),
        "n_counts": F("Micrograph counts", "Points on the measured ladder, log-spaced (plus the set's n).",
                      section="Resolution"),
        "random_draws": F("Random draws", "Random micrograph subsets with as many particles at each count: the "
                                          "comparison, and the points the predicted line is fitted to.",
                          section="Resolution"),
        "sym": F("Symmetry", "The point group of every measured map. Empty: the symmetry chosen for the job the poses "
                             "come from. It is never applied unless the user states it.", section="Resolution",
                 choices=[["", "as the poses' job"]] + SYM_CHOICES, free=True),
        "mask": B("Solvent mask", "The one mask of every measured FSC. Automatic: made once from the full set's map. "
                                  "None: the soft particle sphere only. Or a Create mask job number / .mrc path.",
                  choices=[["auto", "Automatic"], ["none", "None (soft sphere only)"]], free=True,
                  job_types=MASK_JOBS, section="Resolution"),
        "max_res_a": F("Resolution limit (Å)", "Images and maps only to this resolution. 0: three quarters of the "
                                               "resolution of the job the poses come from.", section="Resolution"),
        "pad": F("Padding", "Padding of the 3D spectra: 0 automatic, 1 or 2.", section="Resolution",
                 choices=[[0, "automatic"], [1, "1"], [2, "2"]]),
        "diameter_a": F("Particle diameter (Å)", "For the particle sphere and mask. 0: from the extraction.",
                        section="Resolution"),
        "pose_defocus": F("Defocus from the poses", "When the poses carry their own defocus per particle (template "
                                                    "matching): use it instead of the micrograph's.", section="Resolution"),
        "purge_below": F("Purge: fewer good than", "The purge's dry run lists micrographs with fewer good particles "
                                                   "than this. Nothing is moved by the job: the page's purge card "
                                                   "does that after you confirm.", section="Purge"),
        "purge_outside": F("Purge: everything outside the set", "The dry run also lists every micrograph outside the "
                                                                "set.", section="Purge"),
        "seed": F("Random seed", "The random micrograph subsets and the folds of the feature analysis.",
                  section="Other"),
        "gpus": GPUS(multi=False),
    })

TYPES["Starred"] = dict(
    name="Starred micrographs",
    blurb="The micrographs you starred on any page (★ or the S key while you look at them) as a set of their own: a "
          "gallery to save figures from, the micrographs to pick by hand or to pick at all, RELION files.",
    needs="Stars: star micrographs on the Motion correction & CTF, picking, review or Curate pages (also while they "
          "run, and on the Live page).",
    typical="Whenever you have starred micrographs worth keeping: a figure for a paper, a few micrographs to train a "
            "picker on. Update on its page takes the stars added since.",
    inputs={"micrographs": I("Micrographs", "The Motion correction & CTF job whose micrographs the set is. Empty: the "
                                            "one holding most of the stars.")},
    fields={
        "tags": B("Only these tags", "Only micrographs starred with one of these tags (e.g. \"publication\", "
                                     "\"picking\"; \"untagged\": those without a tag). Empty: every starred "
                                     "micrograph."),
    },
)

TYPES["MicrographSubset"] = dict(
    name="Micrograph subset",
    blurb="A set of micrographs chosen by set operations on other sets (intersection, union, difference), limits on "
          "the micrographs' statistics, their number of picks and a random draw, applied in that order. Picking jobs "
          "take it as their micrographs as they take a Curate job.",
    needs="One or more micrograph sets of one Motion correction & CTF job: the Motion correction & CTF job itself (all "
          "its micrographs), Curate micrographs, Starred micrographs, Best micrographs or another Micrograph subset.",
    typical="The curated micrographs that are also starred; every micrograph except the starred ones; micrographs with "
            "at least one pick of a picking job; a random 200 micrographs to try settings on.",
    inputs={"sets": I("Micrograph sets", "The sets combined first. A Motion correction & CTF job stands for all of its "
                                         "micrographs; give it first with Difference for every micrograph not in the "
                                         "other sets."),
            "picks": I("Picks counted", "A picking job (its kept picks per micrograph), or an Extract or Select job "
                                        "(its particles per micrograph), counted by the picks limits.")},
    fields={
        "sets": B("Micrograph sets", "The sets (kept from the inputs above)."),
        "operation": B("Combine sets by", "Intersection: micrographs in every set. Union: micrographs in any set. "
                                          "Difference: micrographs in the first set and in none of the others.",
                       choices=[["intersection", "Intersection (in every set)"], ["union", "Union (in any set)"],
                                ["difference", "Difference (first set minus the others)"]]),
        "limits": B("Statistics limits", "Applied second, one limit per entry, comma-separated: a statistic, <= or >= "
                                         "(or < >), a value, e.g. \"ctf_fit_a<=5, defocus_a>=8000, ice_a<=400\". "
                                         "Statistics: ctf_fit_a, defocus_a, astigmatism_a, drift_a, local_rms_a (Å), "
                                         "ice_a (Å above the thinnest), ice_ring (%), ctf_score, ctf_rings, "
                                         "ctf_tilt_deg, phase_shift_deg. A micrograph without the value is left out."),
        "min_picks": B("At least this many picks", "Applied third: micrographs with at least this many kept picks "
                                                   "(particles of an Extract or Select) of the picks job. 0: no "
                                                   "lower limit. Micrographs that job has not done are left out.",
                       bounds=(0, None)),
        "max_picks": F("At most this many picks", "Micrographs with at most this many picks; 0: those picked with "
                                                  "none. -1: no upper limit.", section="Picks", bounds=(-1, None)),
        "random_n": B("Random number of micrographs", "Applied last: this many micrographs drawn at random from those "
                                                      "left. 0: all of them.", bounds=(0, None)),
        "random_fraction": F("Random share of micrographs", "Or this share (0 - 1) of them, drawn at random. 0: all. "
                                                            "Not together with the number above.", section="Random",
                             bounds=(0, 1)),
        "seed": F("Random seed", "The same inputs and seed give the same micrographs (0 or more).", section="Random",
                  bounds=(0, None)),
    },
)

TYPES["MergePicks"] = dict(
    name="Merge picks",
    blurb="The picks of two or more picking jobs on the same micrographs as one set: picks closer than a distance are "
          "one particle, and the pick with the best peak stands for it.",
    needs="Two or more picking jobs (automatic, learned, by hand, reviewed or imported) on the micrographs of one "
          "Motion correction & CTF job.",
    typical="A blob pick and a learned pick, or two template sets, each finding particles the other misses; then "
            "Extract particles from this job.",
    inputs={"picks": I("Picking jobs", "The jobs whose picks are merged. The first one listed gives the particle "
                                       "diameter and comes first under the rule First.")},
    fields={
        "picks": B("Picking jobs", "The picking jobs (kept from the inputs above)."),
        "min_distance_a": B("Same particle within (Å)", "Picks closer than this are one particle. 0: half the "
                                                         "particle diameter of the first job.", bounds=(0, None)),
        "rule": F("Best peak by", "How picks of different jobs are compared. Rank: each pick's percentile among the "
                                  "picks of its own job on that micrograph (scores of different pickers are on "
                                  "different scales). Score: the raw scores (jobs of one picker). First: the job "
                                  "listed first wins.", section="Merge",
                  choices=[["rank", "Rank within each job"], ["score", "Raw score"], ["first", "Order of the jobs"]]),
        "min_sources": B("Found by at least", "Keep a particle only when at least this many jobs found it. 1: every "
                                               "pick of every job; 2: only particles two pickers agree on.",
                         bounds=(1, None)),
    },
)

TYPES["Pick"] = dict(
    name="Pick particles (automatic)",
    blurb="Finds particles on the micrographs with a blob of the particle's size, or with templates from 2D class "
          "averages or projections of a 3D map; or traces filaments and places boxes along them.",
    needs="Micrographs from Motion correction & CTF.",
    typical="Start with a blob pick, extract and classify in 2D, select the good classes, then run Learned picking from "
            "that selection: that is the usual way to the best particle set. Templates from good classes are the "
            "alternative when the particle has few distinct views.",
    inputs={"micrographs": I("Micrographs", "The Motion correction & CTF job whose micrographs are picked.")},
    fields={
        "diameter_a": B("Particle diameter (Å)", "The particle's short dimension. Sets the blob size and, with "
                                                 "templates, the binning, search window and spacing. Leave it empty "
                                                 "to measure it on a micrograph: the job waits for you."),
        "templates": B("Templates from job", "Template picking instead of the blob: a 2D classification or "
                                             "selection (its class averages), a Generate projections job (its "
                                             "projections) or a 3D job (projections of its map). 0: blob picking.",
                       job_types=("Class2D", "Select", "ClassAverages", "Projections") + MAP_JOBS),
        "template_classes": B("Template classes", "With 2D templates: only these classes (1-based numbers of the "
                                                  "classification, e.g. \"3, 7, 12\"; a selection: among its own; "
                                                  "empty: all) - click them in the preview. With a Generate "
                                                  "projections job: only these projections (1-based). With a job "
                                                  "with 3D classes: the class whose map is projected (default 1)."),
        "curate": F("Only curated micrographs", "A micrograph set (a Curate micrographs, Starred micrographs, Best "
                                                "micrographs or Micrograph subset job): only the micrographs it "
                                                "accepts are picked (and extracted). Set by choosing that job as the "
                                                "micrographs input. 0: all micrographs.", section="Picking",
                    job_types=SET_JOBS),
        "dark": F("Particles darker than background", "On for cryo-EM (dark protein); off for negative stain.",
                  section="Picking"),
        "pick_on": F("Pick on", "The micrographs as motion-corrected (raw), or the copies the newest finished Denoise "
                                "job of them made (denoised; blob and template picking). Only the positions come "
                                "from the copies: they are placed on the raw micrographs, and Extract cuts the "
                                "particles from the raw micrographs.", section="Picking",
                     choices=[["raw", "Raw micrographs"], ["denoised", "Denoised copies"]]),
        "min_dist_frac": F("Minimum distance between picks (× diameter)", "Picks closer than this fraction of the "
                                                                          "diameter are merged. Smaller finds more "
                                                                          "particles in crowded areas but also more "
                                                                          "duplicates.", section="Picking"),
        "threshold": F("Score threshold", "Picks with a lower score are dropped. Empty: chosen automatically per "
                                          "micrograph (generous; 2D classification cleans up). Can be changed later "
                                          "without picking again.", section="Picking"),
        "max_std": F("Contamination filter: local variation", "Drop picks where the local variation is more than this "
                                                              "many times the micrograph's typical value (carbon "
                                                              "edges, ice crystals).", section="Filters"),
        "max_mean": F("Contamination filter: local brightness", "Drop picks where the local mean differs from the "
                                                                "micrograph's by more than this many standard "
                                                                "deviations (thick ice, carbon).", section="Filters"),
        "blob_shape": F("Blob shape", "Automatic: the first micrographs choose among the disks and rings below, and "
                                      "the job keeps that shape (its page and settings then name it). A disk or a "
                                      "ring of a stated size: that shape for every micrograph, no vote - a compact "
                                      "particle answers best to a disk near its own size, a hollow or ring-like one "
                                      "(a barrel seen from the top) to a ring; a disk much smaller than the particle "
                                      "finds its parts and centres the picks worse. Sizes are fractions of the "
                                      "particle diameter. Plain disk: the full-size disk over the image's local "
                                      "variance, without the automatic shapes' noise threshold (negative stain; "
                                      "older jobs). log: Laplacian of Gaussian over a range of diameters (from the "
                                      "particle diameter to the largest one), as RELION's LoG autopick.",
                        section="Picking", choices=BLOB_SHAPE_CHOICES),
        "diameter_max_a": F("Largest diameter (Å)", "With blob shape log: the largest particle diameter searched; "
                                                    "diameters from the particle diameter up to this one. 0: 1.25 × the "
                                                    "particle diameter.", section="Picking"),
        "upper_threshold": F("Upper score threshold", "Picks scoring above this are dropped: very strong blobs such as "
                                                      "ice, carbon or aggregates (RELION's LoG upper threshold). Empty: "
                                                      "no upper limit.", section="Picking"),
        "noise_floor": F("Noise floor (automatic blob)", "With the automatic threshold of the automatic blob: a pick is "
                                                         "kept only when its plain correlation with the blob reaches "
                                                         "this quantile of the peaks of the micrograph's "
                                                         "phase-randomised copies (weak peaks of empty ice). A threshold "
                                                         "you set is not limited by it. 0: off.", section="Picking",
                         step=0.05),
        "min_score": F("Lowest automatic threshold", "The automatic blob threshold is at least this score. A threshold "
                                                     "you set is not limited by it. 0: off.", section="Picking",
                       step=0.25),
        "learned_confirm": F("Confirm with the learned picker", "With the automatic threshold of the automatic blob: a "
                                                                "candidate below the threshold is also kept where "
                                                                "DeepPick's general network picks the same place. "
                                                                "For crowded micrographs of high contrast; on sparse, "
                                                                "low-contrast micrographs it adds mostly junk. Off: the "
                                                                "threshold alone.", section="Picking"),
        "region_min": F("Lowest P(ice)", "With the region filter: picks with a lower probability of lying on pickable ice "
                                         "go. The Pick page shows the regions and moves this limit without picking again.",
                        section="Filters"),
        "pick_on_carbon": F("Keep picks on carbon", "For a sample that sticks to the carbon film. Off: the region filter "
                                                    "leaves out picks on the carbon beyond the edge of a hole.",
                            section="Filters"),
        "region_filter": F("Filter by micrograph regions", "Also drop picks on support film, thick ice, ice crystals, "
                                                           "edges and the carbon beyond a hole, from a region map of "
                                                           "each micrograph. "
                                                           "Filaments: each trace is cut where it lies on "
                                                           "contamination.",
                           section="Filters"),
        "membrane": F("Membranes", "Trace vesicle membranes in each micrograph and place the "
                                   "picks relative to them. trace: record each pick's distance from the nearest "
                                   "membrane and the membrane's direction, drop nothing. avoid: drop picks centred on "
                                   "a membrane. outside / inside: keep only picks within a distance range on that side "
                                   "(proteins standing on the membrane). along: instead of blob picking, boxes every "
                                   "step along each membrane just outside it (a coated vesicle's surface proteins).",
                      section="Membranes", choices=[["off", "off"], ["trace", "trace (columns only)"],
                                                    ["avoid", "avoid membranes"], ["outside", "outside the membrane"],
                                                    ["inside", "inside the membrane"], ["along", "along the membrane"]]),
        "membrane_bilayer_a": F("Bilayer thickness (Å)", "Distance between the two head-group lines of the bilayer "
                                                         "(35-40 Å for lipid membranes).", section="Membranes"),
        "membrane_offset_a": F("Offset from the membrane (Å)", "along: each box centre moved this far along the "
                                                             "membrane's normal: + outwards (away from the vesicle's "
                                                             "centre), - inwards, 0 on the bilayer; 75 Å by default, where proteins on a vesicle stand. Steps of 10 Å.",
                               section="Membranes", step=10),
        "membrane_undecided": F("Membranes with no clear side", "along with an offset: membranes too straight to tell "
                                                                "outside from inside: drop them, pick both sides, or "
                                                                "keep the less dense side as outside.",
                                section="Membranes", choices=(("drop", "drop"), ("both", "both sides"),
                                                              ("keep", "less dense side out"))),
        "membrane_min_a": F("Nearest distance from the membrane (Å)", "outside / inside: the smallest distance "
                                                                      "of a pick's centre from the middle of the "
                                                                      "membrane (along: the offset sets the distance). 0: "
                                                                      "half the bilayer plus half the particle "
                                                                      "diameter.", section="Membranes"),
        "membrane_max_a": F("Farthest distance from the membrane (Å)", "outside / inside: the largest distance. 0: half "
                                                                       "the bilayer plus the particle diameter.",
                            section="Membranes"),
        "membrane_step_a": F("Step along the membrane (Å)", "along: distance between boxes along a membrane. 0: the "
                                                            "minimum pick distance.", section="Membranes"),
        "membrane_threshold": F("Membrane threshold", "Membranes kept: a traced membrane whose highest bilayer score "
                                                      "reaches this x the micrograph's automatic membrane threshold "
                                                      "(1: as traced; lower keeps fainter membranes, down to 0.5). "
                                                      "Changed on the job's page without tracing again.",
                                section="Membranes"),
        "membrane_min_length_a": F("Shortest membrane (Å)", "Membranes kept: at least this long (down to 100 Å "
                                                           "without tracing again).", section="Membranes"),
        "template_file": F("Template file", "Templates from outside the project: an .mrcs stack of class averages "
                                            "(white protein) or an .mrc map.", section="Templates"),
        "n_projections": F("Map projections", "With a 3D map as template: number of projection directions over the "
                                              "sphere.", section="Templates"),
        "angle_step": F("In-plane angle step (°)", "Rotation step of the templates. 0: automatic (about 6°).",
                        section="Templates"),
        "template_ctf": F("Filter templates by the CTF", "Shapes each template by the micrograph's CTF before "
                                                        "matching, so templates and micrograph have the same "
                                                        "spectrum. Leave it on; turn it off for negative stain, "
                                                        "where the CTF fit is often unreliable.", section="Templates"),
        "filament_width_a": F("Filament width (Å)", "For filaments and helical assemblies: the filament's diameter. "
                                                    "Set it to trace filaments instead of picking single particles; "
                                                    "boxes are then placed along each filament, overlapping, and "
                                                    "each box knows its filament and direction (for helical "
                                                    "processing and for exporting to RELION). The particle diameter "
                                                    "is the width unless you give one. 0: normal particle picking.",
                              level="basic"),
        "filament_step_a": F("Distance between segments (Å)", "With a filament width: how far apart the box centres "
                                                              "are along each filament. Usually a whole number of "
                                                              "helical rises, or 10-30 % of the box. 0: half the "
                                                              "filament width.", level="basic"),
        "figures": F("Control figures", "Which micrographs get a figure with their picks: a sample, all, outliers "
                                        "only, none, or a number N for the first N.", section="Output",
                     choices=[["sample", "Sample"], ["all", "All"], ["outliers", "Outliers"], ["none", "None"]],
                     free=True),
        "gpus": GPUS_SHARED(),
    })

TYPES["ManualPick"] = dict(
    name="Pick by hand, then train",
    blurb="A manual and a learned picker in one job. Click particles on the micrographs, then finish in one of two "
          "ways. Use my picks only: the output is exactly the picks you made, with no training. Or train: the boxer "
          "learns templates from your picks in seconds, suggests picks on the next micrographs for you to check, "
          "learns from rejected examples, then picks every micrograph - on the micrographs you picked it adds the "
          "particles you did not click and leaves your picks as they are.",
    needs="Micrographs from Motion correction & CTF.",
    typical="When a blob pick fails (odd shapes, crowded or dirty ice), or to start template picking without a 2D "
            "classification. 30-50 picks of different views are enough to train. Also when the particles are so few "
            "or so particular that you pick all of them yourself.",
    inputs={"micrographs": I("Micrographs", "The Motion correction & CTF job whose micrographs you pick (a Curate, "
                                            "Starred, Best micrographs or Micrograph subset job: only the micrographs "
                                            "it keeps).")},
    fields={
        "curate": F("Only these micrographs", "A micrograph set (a Curate micrographs, Starred micrographs, Best "
                                             "micrographs or Micrograph subset job): only its micrographs are shown "
                                             "and picked. Set by choosing that job as the micrographs input. 0: all "
                                             "micrographs.", section="Picking", job_types=SET_JOBS),
        "diameter_a": B("Particle diameter (Å)", "The circle drawn around each pick, the templates' window and the "
                                                 "spacing of picks. Leave it empty to measure it on the first "
                                                 "micrograph in the picker."),
        "dark": F("Particles darker than background", "On for cryo-EM (dark protein); off for negative stain.",
                  section="Picking"),
        "templates": F("Templates to learn", "How many templates (2D classes of your picks) the boxer trains; fewer "
                                             "while there are few picks.", section="Boxer"),
        "suggest": F("Micrographs per round of suggestions", "How many new micrographs the boxer picks for you to "
                                                             "check each time.", section="Boxer"),
        "min_dist_frac": F("Minimum distance between picks (× diameter)", "Picks closer than this fraction of the "
                                                                          "diameter are merged. A learned pick this "
                                                                          "close to one of your picks is not added.",
                           section="Picking"),
        "picks_from": F("Output", "Both: your picks and, on every micrograph, the picks of the picker trained on "
                                  "them. My picks only: the output is exactly the picks you made by hand (clicked or "
                                  "accepted), with no training and no template picking. The picker page sets this "
                                  "when you finish (Use my picks only, or Pick all micrographs).", section="Output",
                        choices=[["both", "My picks and the learned picker's"], ["manual", "My picks only"]]),
        "repick_mine": F("Learned picks on the micrographs I picked", "On: the learned picker also picks the "
                         "micrographs you picked by hand and adds the particles you did not click. Your picks are "
                         "never moved or dropped, a learned pick closer than the minimum distance (at least half the "
                         "diameter) to one of yours is not added, and a suggestion you removed stays out. Only candidates that score like your own "
                         "picks on that micrograph are added (at least the 10th percentile of their scores), and at "
                         "most twice as many as you picked unless they score as well as most of yours. Off: every micrograph "
                         "with a pick of yours keeps exactly your "
                         "picks, for micrographs on which you picked every particle and want nothing added.",
                         section="Output"),
    },
)

TYPES["Extract"] = dict(
    name="Extract particles",
    blurb="Cuts the particle images out of the micrographs at the picked positions (box sized for the particle and "
          "its CTF-spread signal).",
    needs="Picks from Pick particles.",
    typical="After picking; then 2D classification. Re-extract later re-centred on a 2D / 3D alignment of these "
            "picks, or with a larger saved box (less binning) for high resolution.",
    inputs={"picks": I("Picks or aligned particles", "A picking job: every pick. A 3D refinement or another 2D / 3D "
                                                      "alignment: only its particles, each cut at its aligned centre; "
                                                      "no picks to choose, the job finds them.")},
    fields={
        "particle_a": B("Particle size (Å)", "The particle's longest dimension. Sets the automatic raw box and the "
                                             "2D mask. Empty: 1.3 × the Pick job's particle diameter."),
        "raw_box": B("Raw box (micrograph px)", "The box cut from the micrograph, in micrograph pixels, moved to the "
                                                "nearest FFT-friendly size (2ᵃ3ᵇ5ᶜ). Empty: automatic, the particle "
                                                "plus its CTF-spread signal at the micrographs' defocus (the 90th "
                                                "percentile of the fitted micrographs, at most 2 µm; 2 µm before 30 "
                                                "are fitted). Arrow keys: the next FFT-friendly box."),
        "box_px": B("Saved box (px)", "The box after Fourier cropping, what the particle stack holds (at most the raw "
                                      "box). The pixel size follows: micrograph pixel size × raw box / saved box. "
                                      "Empty: the raw box (no binning)."),
        "select": B("Only selected particles", "A Select job: extract only its particles. 0: all picks.",
                    job_types=("Select",)),
        "membrane_subtract": F("Subtract membranes", "Subtract vesicle membranes from the "
                                                     "micrograph before the particles are cut: each stretch of "
                                                     "membrane's own mean profile across it, so the bilayer does not "
                                                     "drive the alignment of the proteins standing on it. Uses the "
                                                     "picking job's traced membranes (Pick: Membranes), else traces "
                                                     "them.", section="Membranes"),
        "micrograph_limits": B("Micrographs", "Within the limits: only micrographs inside the limits of the micrograph "
                                              "panel (Every micrograph on the Motion & CTF or Extract page; the saved "
                                              "limits, else the ones it shows) and not left out there by hand. Every "
                                              "picked micrograph: all of them. A Curate job on the picks wins.",
                               choices=[["panel", "Within the panel's limits"], ["none", "Every picked micrograph"]]),
        "recenter": B("Re-centre on aligned particles", "A 2D classification or 3D job that aligned particles "
                                                        "extracted from these picks: only its particles are cut, each "
                                                        "where the alignment put its centre. Only jobs holding shifts "
                                                        "of these picks are offered. 0: every pick, at its position. "
                                                        "Choosing that job as the input does the same.",
                      job_types=("Class2D", "InitialModel", "Refine3D", "LocalRefine", "HeteroRefine", "Class3D",
                                 "ModeMaps")),
        "dedup_a": F("Remove duplicates closer than (Å)", "Of particles whose centres (picked or, with re-centring, "
                                                        "aligned) are closer than this, only the best-scoring is kept. "
                                                        "-1: the distance the 3D jobs use (half the pick diameter; "
                                                        "TemplateMatch: half its pick spacing); 0: keep all.", section="Box"),
        "box_res_a": F("Resolution kept in the box (Å)", "Automatic raw box: large enough to hold the CTF-spread "
                                                        "signal up to this resolution. A finer value gives a bigger box.",
                       section="Box"),
        "dark": F("Particles darker than background", "As the Pick job (default) takes the Pick job's own setting. "
                                                      "Dark: the contrast is inverted so the protein is white "
                                                      "(cryo-EM). White: kept as they are (negative stain).",
                  section="Box", choices=[["pick", "As the Pick job"], [True, "Dark (cryo-EM): invert"],
                                           [False, "White (negative stain): keep"]]),
        "refocus": F("CTF refocusing (experimental)",
                     "Experimental: 2 or 3 cuts each particle in a window of 2 or 3 times the box, multiplies it by "
                     "its CTF there and keeps only the box, so a compact box holds the high-resolution signal the "
                     "CTF spreads around the particle. 0: off. Extracted from the particles of a refinement, CTF "
                     "refinement or polishing, each particle is multiplied by its own refined CTF (defocus, "
                     "astigmatism, phase shift), which its table row also gets; from picks, by the micrographs' CTF. "
                     "2D classification, ab initio and 3D refinement take such particles, and polishing reads the "
                     "movies again; CTF refinement and subtraction do not. So extract with 0 first, refine and run "
                     "CTF refinement, then extract again with 2 or 3 from those particles. Particles whose beam tilt, "
                     "trefoil, magnification or even aberrations CTF refinement corrects are refused (those "
                     "corrections would be lost).", section="Box"),
        # (in tests leaving out particles next to junk did not improve the map)
        "junk_mask": F("Junk columns", "Automatic: each particle gets the share of its box on junk (carbon, edges, "
                                       "contamination of the micrograph's region map) and its distance to the nearest "
                                       "junk, for filters and plots. Particles next to junk are weaker on average, but "
                                       "leaving them out does not usually improve the map. Also normalise on ice: the "
                                       "background statistics from the ice around each particle only (changes exported "
                                       "stacks; Celeris's own jobs normalise each image again). Off on negative stain "
                                       "(filament segments get the columns too).", section="Box",
                       choices=[["auto", "Automatic (columns)"], ["columns", "Columns"],
                                ["on", "Columns and normalise on ice"], ["off", "Off"]]),
        "dtype": MRC_PRECISION(),
        "particle_format": PARTICLE_FORMAT(),
        "export": F("Also write for", "Write particles.star (RELION) and / or particles.cs (cryoSPARC) at the end.",
                    section="Output", choices=[["relion", "RELION"], ["cryosparc", "cryoSPARC"]]),
        "gpus": GPUS_SHARED(),
    })

TYPES["ImportParticles"] = dict(
    name="Import particles (RELION / cryoSPARC)",
    blurb="Brings particles from RELION (.star) or cryoSPARC (.cs / .csg) into the project, with their micrographs, "
          "CTF and images, to use like an extraction.",
    needs="A RELION particles .star, a cryoSPARC particles .cs / .csg file, or a plain particle stack (.mrcs) - without "
          "CTF values it imports as no CTF.",
    typical="Instead of the movie jobs, to continue processing particles made elsewhere.",
    inputs={},
    fields={
        "path": B("Particles file", "RELION particles .star, cryoSPARC particles .cs / .csg (e.g. an extraction's "
                                    "J12_particles.csg), or a plain stack (.mrcs). Without micrograph names and "
                                    "coordinates each stack file stands in for a micrograph (no re-centring)."),
        "ctf": B("CTF", "Auto: the input's CTF values, or no CTF when it has none. Phase flip only: its CTF, but "
                          "particle jobs only flip the phases. None: ignore its CTF values (the images are used as "
                          "they are).", choices=[["auto", "Auto (from the file)"], ["fit", "Its CTF, corrected"],
                                                 ["flip", "Its CTF, phase flip only"], ["none", "None"]]),
        "stain": F("Negative stain", "The particles are negatively stained: the jobs after this one start from "
                                     "stain defaults.", section="Input"),
        "apix": F("Pixel size (Å)", "Pixel size of the input images. 0: from the file. A value given replaces the "
                                  "file's own (said in the warnings when they differ by more than 1 %).",
                  section="Input"),
        "particle_a": B("Particle size (Å)", "The particle's longest dimension; the 2D mask is 1.25 × this. 0: 60 % "
                                             "of the box."),
        "particle_apix": B("Pixel size after binning (Å)", "Fourier-bin the particles to this pixel size while "
                                                         "copying. 0: keep the input's."),
        "invert": B("Invert contrast", "Whether the protein is dark in the input images (and gets inverted). Auto "
                                       "decides from the data.",
                    choices=[["auto", "Auto (from the data)"], ["yes", "Yes (protein dark in input)"],
                             ["no", "No (protein already white)"]]),
        "project_dir": F("Base folder of relative paths", "Where the input's relative image paths start (the "
                                                          "RELION / cryoSPARC project folder). Empty: found from the "
                                                          "file's location.", section="Input"),
        "sym": F("Symmetry of imported poses", "The point group the input's 3D poses were refined in (C1, Cn, Dn, T, "
                                               "O, I). A refinement of them with another symmetry first finds that "
                                               "group's axes.", section="Input"),
        "beam_tilt_groups": F("Beam-tilt groups", "The particles' beam-tilt (optics) groups, which CTF refinement "
                                                  "fits beam tilt for and exports write. The file's own: its optics "
                                                  "groups (or RELION 3.0 beam-tilt classes). EPU file names: from the "
                                                  "micrograph names, as EPU_beamtiltclasses. Automatic: the file's "
                                                  "when it has several, else EPU names.", section="Input",
                              choices=[["auto", "Automatic"], ["input", "The file's own"],
                                       ["epu_name", "EPU file names"], ["none", "One group"]]),
        "micrograph_apix": F("Micrograph pixel size (Å)", "Pixel size of the micrographs a RELION star's "
                                                          "coordinates are in. 0: the star's rlnMicrographPixelSize, "
                                                          "else a micrograph's header, else the movies' pixel size "
                                                          "(too small for super-resolution movies binned in motion "
                                                          "correction: the import warns).", section="Input"),
        "relion_optics": F("RELION optics", "A RELION star's fitted optics per optics group (beam tilt, odd and even "
                                            "Zernike aberrations, magnification matrix). Apply: every job corrects the "
                                            "images and CTF for them, as for a CTF refinement applied on the fly. Keep: "
                                            "only written back on export and used as a CTF refinement's start.",
                           section="Input", choices=[["apply", "Apply"], ["keep", "Keep for export only"]]),
        "copy_images": F("Copy the images into the project", "Off: the particles are read where they are (an import "
                                                             "takes seconds; the files must stay there). On: written "
                                                             "into the project as new stacks (minutes for thousands "
                                                             "of micrographs). Binning always copies.",
                         section="Output"),
        "particle_format": PARTICLE_FORMAT("the copied stacks (Copy the images, or binning)", dtype=False),
    })

TYPES["Select"] = dict(
    name="Select classes",
    blurb="Keeps the particles of the good classes of a classification: you choose them in the gallery, or they are "
          "chosen automatically.",
    needs="A 2D or 3D classification (it may still be queued: the selection is made when it has finished).",
    typical="After 2D classification, before Ab initio 3D. Schedule it ahead with the classification; jobs queued "
            "on it wait for the choice.",
    inputs={"source": I("Classification", "The classification whose classes are chosen, or a Score particles "
                                          "against a map job (the particles above its threshold).")},
    fields={
        "mode": B("Who chooses", "Wait for me: when the classification has finished, the job waits for you to click "
                                 "the classes in its gallery. Automatic: 2D classes standing out by resolution and "
                                 "contrast are kept; 3D classes by the rule below. It proposes a choice: check its gallery; on "
                                 "negative stain it does not work. After a Score particles against a map job: wait for your "
                                 "threshold on its page, or keep the particles above its default threshold.", choices=[["wait", "Wait for me"],
                                                                      ["auto", "Automatic"]]),
        "auto_rule": F("Automatic rule, 2D classes", "Split: the classes above a split of their resolution and contrast "
                       "scores. Evidence: the classes whose score reaches a fixed floor; the score adds Class2D's signal, "
                       "resolution and contrast and subtracts overlapping neighbour picks and straight edges, and the "
                       "terms of each class are listed.", level="advanced", section="Automatic choice of 2D classes",
                       choices=[["split", "Split"], ["evidence", "Evidence score"]]),
        "res_margin_a": F("Within this of the best class (Å)", "Automatic, 3D classes: keep the classes at most this many "
                          "Å worse than the best class (corrected masked FSC 0.143) ...", level="advanced",
                          section="Automatic choice of 3D classes"),
        "min_share": F("Least share of the particles", "... that hold at least this share of the particles (0.05: "
                       "5 %). If no class passes, the best class is kept; if no class has a resolution, the job "
                       "waits for your choice.", level="advanced", section="Automatic choice of 3D classes"),
    })

TYPES["Class2D"] = dict(
    name="2D classification",
    blurb="Sorts the particles into 2D class averages, to see the views and to separate good particles from junk.",
    needs="Particles from Extract particles (or a selection, polished or subtracted particles); or subtomogram "
          "particles (a TomoExtract, or a tomography refinement).",
    typical="After extraction; then select the good classes (Select classes) and run Ab initio 3D. For subtomograms: "
            "after TomoExtract, select the good classes and refine them (TomoRefine3D). The gallery can sort the "
            "classes by predicted quality (a score learned from labelled classes, shown per class with its reason): "
            "an order to look at, the choice stays yours.",
    inputs={"particles": I("Particles", "The particles to classify: an extraction or a selection of one; or "
                                        "subtomogram particles (TomoExtract): each one's tilt image nearest 0°.")},
    fields={
        "n_classes": B("Number of classes", "How many 2D classes. More classes separate views and junk more finely "
                                            "but each class gets fewer particles; 50-200 is usual."),
        "diameter_a": B("Mask diameter (Å)", "Diameter of the circular mask on the particles. 0: 1.25 × the "
                                             "particle size given at extraction (filament segments: 0.86 × the box; particles imported "
                                             "without a size: 75 % of the box, with a warning)."),
        "max_res_a": B("Highest resolution used (Å)", "Finest resolution used in alignment and the averages. 0: the "
                                                     "particles' Nyquist, but not finer than 6 Å. A value typed here may "
                                                     "be finer than 6 Å (e.g. 4 for high-resolution classes); the limit "
                                                     "is then 1.1 × the particles' Nyquist (2 × the pixel size), and "
                                                     "a finer value enlarges the working box: more GPU memory and time."),
        "poses_from": F("3D poses of the particles", "The job whose 3D poses these particles keep: the refinement or "
                        "3D classification chosen as the particles. A selection of the classes is reconstructed or "
                        "refined at those poses.", section="Workflow"),
        "stream": F("Run while extraction is going", "Start classifying while the Extract job still runs: rounds on "
                                                     "the particles so far, each starting from the last round's "
                                                     "classes, and a final round on all particles when extraction "
                                                     "ends.", section="Workflow"),
        "one_way": F("Turn the classes one way", "Write every class turned in plane to match the largest class, "
                                                 "with its long axis horizontal (filaments along x, one direction); "
                                                 "the particles' angles change to match. The gallery's 'one way' "
                                                 "view shows any classification like this without rewriting it.",
                     section="Classification"),
        "preserve_rare": F("Preserve rare particles", "Give small classes time to develop and check their signal "
                           "against opposite-half averages and randomized copies before replacing them. "
                           "Retain more candidate classes during alignment. Takes longer; compare rare-view "
                           "recovery and downstream 3D quality on your data.", section="Classification"),
        "align_cap": F("Keep the alignment limit in final passes", "On (default): the final passes over all particles "
                       "align no finer than the earlier batches did. Off: they follow the classes' own resolution, "
                       "which gives sharper class averages on binned data but takes about 40 % longer without better "
                       "classes; part of the extra sharpness can be noise the alignment "
                       "fitted.", section="Classification"),
        "invert": F("Invert contrast", "Auto: as extracted - Extract stores the protein white (dark particles are "
                                       "inverted as they are cut out), so nothing is guessed; particles from outside a "
                                       "project are decided from their average. No: as stored. Yes: invert them (a "
                                       "stack extracted with the wrong 'particles darker' setting; the 3D jobs after "
                                       "it invert too).", section="Contrast",
                    choices=[["auto", "Auto (as extracted)"], ["no", "No (as stored)"], ["yes", "Yes (invert)"]]),
        "particle_scale": F("Fit each particle's contrast", "Fit a contrast (amplitude) per particle for every class "
                                                            "and angle, for data whose contrast varies (stain "
                                                            "thickness, ice). Off by default: on negative-stain "
                                                            "particles it made the classes worse overall.",
                            section="Contrast"),
        "min_per_class": F("Particles per class (small sets)", "A small set gets fewer classes: at most one class per "
                                                            "this many particles (at least 2). 0: always the number of "
                                                            "classes asked for. With too many classes for few "
                                                            "particles, classes sort particles by their neighbours "
                                                            "instead of their views.", section="Classification"),
        "seeds": F("Repeats with different seeds", "More than 1: independent repeats; each particle then gets the "
                                                   "probability that it lands in a good class across repeats.",
                   section="Classification"),
        "n_iter": F("Iterations", "Iterations of the classification (0: 25); more (40) when classes still change at the end "
                                  "of a run or views mix. The last few are full passes over every particle.",
                    level="basic"),
        "helical": F("Filament segments (helical)", "Auto: for filament segments (each knows its filament's traced "
                                                    "direction) every segment's in-plane angle stays near that "
                                                    "direction, either way round, so each class has its filament "
                                                    "along x and its layer lines upright. On / Off: always / never.",
                     section="Filaments", choices=[["auto", "Auto (filament segments)"], ["on", "On"], ["off", "Off"]]),
        "membrane_psi_sigma_deg": F("Membrane up (°)", "Particles picked along a membrane: keep each one's "
                                                      "membrane normal pointing up in its class (Gaussian prior of "
                                                      "this width on the in-plane angle), so the classes come out "
                                                      "upright, outside up. 0: angles free.", section="Membranes"),
        "helical_psi_sigma_deg": F("In-plane prior width (°)", "How far a segment's angle may stray from its filament's "
                                                               "traced direction (a Gaussian of this width, cut at 3×). "
                                                               "5° as in RELION.", section="Filaments"),
        "helical_tube_a": F("Tube width (Å)", "Masks the class averages to a band this wide along the filament and "
                                              "centres them only across it. 0: the circular mask only; -1: 1.3 times the "
                                              "filament width the segments were picked with.",
                            section="Filaments"),
        "filament_groups": F("Sort filaments into groups", "More than 1: the filaments are sorted into this many groups "
                                                           "by how their segments spread over the classes (e.g. "
                                                           "polymorphs with different crossovers); each segment gets "
                                                           "its filament's group. 0: not sorted.", section="Filaments"),
        "tilt_images": F("Tilt images per particle (tomography)", "For subtomogram particles (a TomoExtract or a "
                                                                  "tomography refinement as the input): 1 = each "
                                                                  "particle's tilt image nearest 0° (the least dose) "
                                                                  "with its own CTF; 3 = the sum of its three tilts "
                                                                  "nearest 0° (within 10°). Not used on "
                                                                  "single-particle images.", section="Tomography"),
        "align": F("What is aligned", "Both (default): every particle's in-plane angle and shift are searched. "
                   "Rotation only: shifts are not searched, every particle stays at its pick (a smaller search; the "
                   "classes are not re-centred). Shift only: the in-plane angle is fixed at 0, as extracted (a much "
                   "smaller search). Shift only, membrane normal up: the angle is fixed so that each particle's "
                   "membrane normal points up (particles picked along a membrane; refused without the normals), "
                   "to the nearest angle of the search. Use a restricted search when the picks already share the "
                   "angle or the centre, e.g. along a membrane, so the classes cannot drift off that geometry.",
                   section="Alignment search",
                   choices=[["both", "Rotation and shift"], ["rotation", "Rotation only (no shifts)"],
                            ["shift", "Shift only (angle fixed at 0)"],
                            ["shift_membrane", "Shift only, membrane normal up"]]),
        "max_shift_a": F("Largest move per iteration (Å)", "How far a particle may move per iteration: each iteration "
                         "searches shifts within this distance of where the last one put it (16 by default; the step "
                         "is set by the resolution). Raise it, with more steps, for picks far off their particles' "
                         "centres.",
                         section="Alignment search"),
        "max_trans_half": F("Shift steps each way", "At most this many shift steps either side of the particle's "
                            "position per iteration (4: a 9 × 9 grid). More steps let a particle move further when the "
                            "step is small; the time grows with the grid's area ((2 × steps + 1)²).",
                            section="Alignment search"),
        "trans_div": F("Shift step (resolution ÷)", "The shift step is the current alignment resolution divided by "
                       "this (4: a quarter of it). Larger: finer steps, a shorter reach per iteration.",
                       section="Alignment search"),
        "max_offset_a": F("Largest total move (Å)", "The total distance a particle may move from its pick over all "
                          "iterations. -1: a quarter of the mask diameter.", section="Alignment search"),
        "trans_far_a": F("Wide shift ring (Å)", "Also search every second shift step beyond the local grid, out to "
                         "this distance from the particle's position. The position comes from the particle's best "
                         "class, and the local grid only reaches a few steps from it; with the ring, every class can "
                         "find its own best shift - look-alike classes whose centres sit apart on the same particle "
                         "(e.g. a three-armed and a two-armed view) are then told apart better. 0: off (default); "
                         "-1: 0.12 × the mask diameter (30 Å for a 250 Å mask). Iterations take about "
                         "1.5-2 × as long at 30 Å.",
                         section="Alignment search"),
        "precenter_a": F("Centre particles first (Å)", "On its first visit, each particle is centred within this "
                         "distance on the round average of all classes before the local search, so a particle picked "
                         "well off its centre starts near it. 0: off (default). -1: 0.15 × the mask diameter.",
                         section="Alignment search"),
        "psi_step_min": F("Finest in-plane step (°)", "Every in-plane angle is searched each iteration, in steps set "
                          "by the resolution and the mask diameter; never finer than this.",
                          section="Alignment search"),
        "psi_step_max": F("Coarsest in-plane step (°)", "The in-plane step is never coarser than this (at the start, "
                          "when the resolution is low).", section="Alignment search"),
        "psi_factor": F("In-plane step factor", "Scales the in-plane step set by the resolution and the mask "
                        "diameter: below 1 finer angles (slower), above 1 coarser (faster).",
                        section="Alignment search"),
        "march_margin": F("Align past the resolution estimate (shells)", "Align past each class's resolution estimate "
                          "by this many Fourier shells. 0 (default): stop at the estimate. With few particles per "
                          "class (many classes, a small set) the estimate stays coarse and so does the alignment; 10 "
                          "shells can keep a rare view together at 50 classes, at about 2-5 × the GPU time. Too many "
                          "shells can fit noise on weak data.",
                          section="Alignment search"),
        "hard_pose": F("Best pose only", "On: each particle counts at its single best angle and shift for each "
                       "class (faster). Off: weighted over every angle and shift. Auto (default): on from 20,000 "
                       "particles.", section="Alignment search",
                       choices=[["auto", "Auto (on from 20,000 particles)"], ["on", "On"], ["off", "Off"]]),
        "init_refs": F("Start classes from", "Start the first classes from class averages instead of averages of "
                       "random particles: a 2D job's number with class numbers (119:10 or 119:10,9; the number "
                       "alone: all its classes) or an .mrc / .mrcs file (refs.mrcs:2,5, images counted from 1); "
                       "several separated by spaces. They are resampled to these particles' pixel size and box; the "
                       "other classes start as usual. Empty (default): every class starts from random particles.",
                       section="Starting classes", free=True, job_types=["Class2D", "ClassAverages", "Select"]),
        "init_hold_iter": F("Hold the starting classes (iterations)", "Keep the starting classes for this many "
                            "iterations: each stays its own image, only scaled to the detail its particles support, "
                            "and is never replaced. An image the particles do not resemble loses them. 0 (default): "
                            "they change from the first iteration.", section="Starting classes"),
        "gpus": GPUS(),
    })

TYPES["MapScore"] = dict(
    name="Score particles against a map",
    blurb="Removes junk with a 3D map: every particle is scored by how much better it matches the map's projections "
          "than structureless controls (its own image with the phases scrambled). On its page you move a threshold "
          "on the histogram of particles vs controls - it starts where 5 % of the controls pass - see what is kept "
          "and removed per micrograph and per 2D class, look at particles either side of it, drop whole 2D classes, "
          "and keep the particles as a Select job for refinement or 2D classification (or keep the removed ones, "
          "to look at what was taken out).",
    needs="Particles (an extraction, a selection, or a 2D classification) and a 3D map of the same particle.",
    # (in tests removing the lowest scorers of 2D-cleaned particles kept the resolution with fewer particles, better
    # than a random subset of the same size, but did not improve on keeping all)
    typical="After 2D classification and a first map: to remove the junk that 2D classification left inside "
            "good-looking classes (ice, carbon edges, aggregates that average into a reasonable class) before "
            "refinement; to choose 2D classes by their fit to the map rather than by eye; or to compare two particle "
            "sets (pickers, selections) by how many of their particles the map supports. At the default 20 Å it tells "
            "particle-like density from junk, not one conformation of a protein from another (use 3D classification "
            "for that). On particles already cleaned by 2D classification the lowest scorers are mostly weak "
            "particles: removing them keeps the resolution with fewer particles but does not usually improve on "
            "keeping all - look at the removed ones before deciding. Schedule a Select job after it to wait for your "
            "choice, or in automatic mode to keep the particles above the default threshold.",
    inputs={"particles": I("Particles or 2D classes", "The particles to score. When they descend from a 2D "
                                                      "classification (its job, a selection of its classes, or a "
                                                      "re-extraction of them) each class gets its share of "
                                                      "particles the map supports, and classes can be dropped."),
            "map": I("Map", "The 3D map the particles are scored against (any job with a map: a refinement, ab "
                            "initio model, class map, sharpened, density-modified or imported map).")},
    fields={
        "keep_fpr": B("Default threshold: controls passing", "Where the threshold starts on the page (and what an "
                                                             "automatic selection keeps): the score that this share "
                                                             "of the structureless controls reaches, i.e. the rate "
                                                             "at which an image without structure would be kept. "
                                                             "0.05 = 5 %; lower keeps fewer, cleaner particles."),
        "auto_select": F("Make a selection when done", "When the job finishes, make a Select job of the particles "
                                                       "above the default threshold (jobs can then be queued on "
                                                       "it). Off: you choose on the job's page.", section="Workflow"),
        "res_a": B("Comparison resolution (Å)", "Particles and projections are compared to this resolution. Low "
                                                "resolution carries the shape; finer adds noise and time."),
        "max_particles": B("Particles scored", "Score a random subset of this many particles (class shares need "
                                               "about 200 per class). 0: all."),
        "map_class": B("Map class", "For a map job with several classes: the class map (1-based; choosing one class "
                                    "of the job as the map sets it). 0: the class with most particles."),
        "decoy_res_a": F("Decoy resolution (Å)", "Also score against a structureless decoy that keeps only the map's "
                                                 "envelope up to this resolution; a particle fits by how much better "
                                                 "it matches the map than the decoy, so ice and carbon edges do not "
                                                 "pass. 0: map score alone.", section="Scoring"),
        "quantile": F("Class shares: control quantile", "For the per-class shares and the class proposal, a "
                                                        "particle fits when it beats this quantile of the "
                                                        "phase-randomised controls (0.99 = better than 99 % of "
                                                        "them).", section="Class proposal"),
        "propose_over_chance": F("Propose class: × chance", "Propose a 2D class when (with 95 % confidence) its share "
                                                            "of fitting particles is at least this many times the "
                                                            "chance rate ...", section="Class proposal"),
        "propose_relative": F("Propose class: × best classes", "... and at least this fraction of the median share of "
                                                               "the 10 best classes. Lower keeps more classes.",
                              section="Class proposal"),
        "n_dirs": F("Projection directions", "Directions over the sphere the map is projected in.", section="Search"),
        "psi_step": F("In-plane angle step (°)", "Rotation step of the search.", section="Search"),
        "shift_a": F("Maximum shift (Å)", "Largest shift searched around the box centre, in whole pixels of the "
                                           "comparison grid (about the comparison resolution / 2.2 Å each): rounded "
                                           "to the nearest pixel and at least one, so the search can reach a little "
                                           "past this value.", section="Search"),
        "diameter_a": F("Comparison circle diameter (Å)", "Diameter of the circle the correlation is computed in. 0: "
                                                          "the particle size given at extraction.", section="Search"),
        "seed": SEED,
        "gpus": GPUS(multi=False),
    })

TYPES["InitialModel"] = dict(
    name="Ab initio 3D",
    blurb="Builds a first 3D map from scratch, without a starting model: from 2D classes and their particles, or from "
          "the particles alone (a random start and minibatch projection matching).",
    needs="A 2D classification (choose its classes), a Select classes job, or any particles (an extraction, a "
          "selection, a refinement, a 3D classification or one of its classes).",
    typical="After 2D selection; or straight after extraction, without 2D classes. Gives the starting map (and poses) "
            "for 3D refinement.",
    inputs={"class2d": I("2D classes or particles", "A 2D classification (pick its classes below) or a selection of its "
                                                    "classes; or any particles (an extraction, a selection, a refinement, "
                                                    "a 3D classification or one of its classes), which then start from "
                                                    "a random map, no 2D run; their poses are not used.")},
    fields={
        # (on the benchmark panel the particle start gave a correct map more often than the 2D classes)
        "start": B("Start from", "2D classes: a map from the class averages, then the particles. Particles: a random "
                                 "map, refined against random batches of the particles (minibatch projection "
                                 "matching: each round the map moves towards the batch's reconstruction), no "
                                 "2D run needed; junk in the "
                                 "stack goes into the map, so several maps or a cleaned stack help when it is dirty. "
                                 "Automatic: particles, which give a correct map more often; the 2D classes are safer "
                                 "at very low signal-to-noise.",
                   choices=[["auto", "Automatic"], ["classes", "2D classes"], ["particles", "Particles (random start)"]]),
        "sym": SYM("Point-group symmetry imposed on the map (C1, Cn, Dn, T, O, I). It is applied only when you state it "
                   "(the job does not test other groups): set it from what you know or see in the 2D "
                   "classes, e.g. an n-fold top view; C1 is the safe start."),
        "classes": B("Classes to use", "Classes of the input (1-based numbers, e.g. \"1, 4, 9\"): of a 2D "
                                       "classification, the 2D classes; of a 3D classification (HeteroRefine, Class3D, "
                                       "...), the 3D classes whose particles enter the random start. Empty: all "
                                       "populated classes."),
        "n_models": B("Number of maps", "More than 1: that many maps, with the particles sorted among them (ab "
                                        "initio 3D classes)."),
        "seeds": F("How the maps start", "With several maps. Independent: every map is built from its own share of "
                                         "the 2D classes, so different structures each get a start (heterogeneous "
                                         "data). Consensus: one map first, then the particles are classified at its "
                                         "poses (every class starts from the same structure).",
                   section="3D classes", choices=[["independent", "Independent (one per map)"],
                                                  ["consensus", "One consensus map, then split"]]),
        "max_box": F("Largest map size (px)", "Caps the map box to save GPU memory and time (Nyquist gets coarser). "
                                              "Empty or 0: the 2D classification's working box.", section="Memory"),
        "mask": F("Solvent mask", "Automatic: a mask made from the map every iteration once below 15 Å. None: the "
                                  "soft particle sphere only.", section="Masking",
                  choices=[["auto", "Automatic"], ["none", "None (soft sphere only)"]]),
        "seed": SEED,
        "gpus": GPUS(),
        "start_check": F("Check against a particle start", "Starting from 2D classes, one model: a second map is "
                                                           "also grown from a random start and the particles alone, and "
                                                           "the map the particles fit better is kept. The 2D classes can "
                                                           "agree with a wrong map (few views, junk classes, a "
                                                           "near-spherical particle). Takes the time of a particle start "
                                                           "more.", section="From particles"),
        "band": F("Resolution band", "Starting from particles: the resolution the map is grown at. Automatic: high "
                                     "for a small particle (mask diameter 180 Å or less, about 145 Å across the "
                                     "particle), standard otherwise. Standard: from "
                                     "about 25-40 Å to the final resolution (10 Å), as for most particles. High: "
                                     "the standard band's map first, then from it 5 to 3.5 Å, for small particles "
                                     "(about 30-100 kDa) whose low-resolution shape does not fix their orientation; "
                                     "the particles are loaded to 3.5 / 1.2 Å (about 2.9 Å), the map is built from sums over "
                                     "many batches of particles, and the refinement after it starts there. One model "
                                     "only; needs particles at about 1.45 Å/px or finer. High can take hours; "
                                     "standard on a small particle may give a wrong map: the job warns of either.",
                  choices=[["auto", "Automatic (by particle size)"], ["standard", "Standard"],
                           ["high", "High (small particles)"]], section="From particles"),
        "sym_route": F("Symmetry route", "Starting from particles, a Cn or Dn symmetry: how the map reaches it. C1 "
                                         "first, then a global search: the whole ab initio without symmetry, the "
                                         "symmetry axes found in that map, the map symmetrised, and every particle "
                                         "searched over all orientations in it with the symmetry imposed. Direct: the "
                                         "symmetry imposed after a short first stage in C1 (the route before). "
                                         "Automatic: C1 first for Cn and Dn on the particle start with one model (direct "
                                         "when the C1 map's axes do not hold), direct otherwise. The symmetry "
                                         "you state is always imposed; the job warns when the C1 map does not show it.",
                       choices=[["auto", "Automatic"], ["c1_then_global", "C1 first, then a global search"],
                                ["direct", "Direct"]], section="From particles"),
        "diameter_a": F("Particle diameter (Å)", "Starting from particles: diameter of the particle's mask, and what the "
                                                 "search scales with. 0: from the extraction.", section="From particles"),
        "max_res_a": F("Finest resolution (Å)", "Starting from particles: finest resolution loaded, which sets the map's "
                                                "pixel size. 0: Nyquist, but not finer than 6 Å; with band high, the band's last "
                                                "resolution / 1.2.", section="From particles"),
        "max_particles": F("Most particles used", "Starting from particles: a larger stack is reduced to this many at "
                                                  "random, as a first map does not need more. A 3D refinement or "
                                                  "multi-model refinement from this job refines them all: those not "
                                                  "used here search all orientations first.", section="From particles"),
        "sgd_rounds": F("Rounds", "Starting from particles: rounds of minibatch projection matching from the random map.",
                        section="From particles"),
        "sgd_batch_start": F("Particles per round, first", "Starting from particles: particles in the first round. A small "
                                                           "batch is noisy, which lets the map leave a wrong start.",
                             section="From particles"),
        "sgd_batch_end": F("Particles per round, last", "Starting from particles: particles in the last round.",
                           section="From particles"),
        "sgd_res_start_a": F("Starting resolution (Å)", "Starting from particles: resolution of the first round. 0: the "
                                                        "particle diameter / 8, between 25 and 40 Å.",
                             section="From particles"),
        "sgd_res_end_a": F("Final resolution (Å)", "Starting from particles: resolution of the last round, before the "
                                                   "refinement with half sets.", section="From particles"),
        "sgd_shift_a": F("Shift range (Å)", "Starting from particles: how far from the box centre particles are looked "
                                            "for. 0: from what centred them. After a 2D classification: 1.25 times "
                                            "the 90th percentile of its offsets, at least a tenth of the mask "
                                            "diameter; classes centred beside their particles (a median offset above "
                                            "0.15 times the mask diameter, the particles mostly on one side of the "
                                            "class image) are left out when they hold more than a tenth of the "
                                            "particles and the other particles' 90th percentile is within a tenth "
                                            "of the mask diameter. A tenth for particles a picker or an "
                                            "alignment centred and for imported particles with coordinates and no "
                                            "alignment offsets, a quarter for other imported particles.",
                         section="From particles"),
        "sgd_starts": F("Random starts", "Starting from particles: more than 1 runs that many random starts. In C1 they "
                                         "are compared with each other and the ones that agree are averaged (a start "
                                         "that found another map is left out). This also holds for the C1 run that the "
                                         "default route for Cn and Dn makes first. In the direct route with a symmetry "
                                         "above C1 the one that particles left out of the search fit best is kept.",
                        section="From particles"),
        "sgd_positive": F("Positivity rounds", "Starting from particles: share of the first rounds whose map is clamped to "
                                               "positive values (0.1). Early it helps a random start; on noisy data a longer "
                                               "clamp pulls the map to a round blob.", section="From particles"),
        "sgd_center": F("Keep centred by", "Starting from particles: how the map is kept centred. mass (default): each "
                                            "round's map moved to its centre of mass, which can move a right map away when "
                                            "the density is off the particle's centre (a micelle, a bound Fab). shift: moved "
                                            "to where the particles' own centres put it (C1 and Cn; experimental). none.",
                        choices=[["mass", "Centre of mass"], ["shift", "Particle centres (experimental)"], ["none", "None"]],
                        section="From particles"),
        "sgd_sym_fallback": F("Symmetry fallback", "Starting from particles, Cn symmetry: when the first map (made without "
                                                   "symmetry) scores close to or below its control, grow the map again with "
                                                   "the symmetry imposed from the start, at a finer resolution, and "
                                                   "keep whichever of the two maps held-out particles fit better. On by "
                                                   "default; it runs only when the first map's margin is that "
                                                   "small.",
                              section="From particles"),
    })

def _view_fields(section):
    """limit_tilt_deg and its two optional edges (viewlimit.py) of the 3D refinements; web/tiltlimit.js draws the views
    searched under limit_tilt_deg's row (the sphere, and the poses job's views on a map with the edges to drag)."""
    return {
        "limit_tilt_deg": F("Limit the views searched (°)", "RELION's --limit_tilt: 0 searches the whole sphere. A "
                                                            "positive X searches only side views (tilt X to 180 − X), a "
                                                            "negative X only top and bottom views (tilt below |X| or "
                                                            "above 180 − |X|). Tilt is measured from the z axis of the "
                                                            "map being refined (when the symmetry differs from the "
                                                            "starting job's, the map is first turned to put the n-fold "
                                                            "axis on z); a view counts as searched when any of its "
                                                            "symmetry copies is. Every search keeps to it; starting "
                                                            "poses outside move to the nearest edge and are searched "
                                                            "again inside it.", section=section),
        "limit_tilt_min_deg": F("Top cap edge (tilt °)", "Optional: the top cap's edge instead of |X| (0: from the limit "
                                                         "above). In C1 a top and a bottom view differ, so the two caps "
                                                         "may differ; the sign of the limit still says which side is "
                                                         "searched.", section=section),
        "limit_tilt_max_deg": F("Bottom cap edge (tilt °)", "Optional: the bottom cap's edge instead of 180 − |X| (0: "
                                                            "from the limit above).", section=section),
    }


# the dynamic mask's schedule (masking.tighten_settings), shared by Refine3D, HeteroRefine and LocalRefine
MASK_TIGHTEN_HELP = ("With the automatic (dynamic) mask: how it follows the resolution once the map is finer than 8 Å. "
                     "Off: the same edges at every resolution (3 Å of ones, a 6 Å soft edge). Edges: they shrink to "
                     "1.5 and 4.5 Å by 3 Å. Peak: a dynamic mask thresholded at 20 % of the map's peak (the map at "
                     "its resolution, 6 + 8 Å edges): a micelle or a weak domain falls out as the map sharpens. Peak, tighter "
                     "edges: the same with the edges shrinking to 3 + 5 Å.")
MASK_TIGHTEN_CHOICES = [["off", "Off (same edges at every resolution)"], ["edges", "Edges shrink"],
                        ["peak", "Peak threshold"], ["peak_edges", "Peak threshold, edges shrink"]]

# the 3D refinement form's sections (their one-line help and order: REFINE3D_SECTIONS below)
S_START, S_SPEED, S_POSE, S_MASK = "Symmetry and starting map", "Resolution and speed", "Pose search", "Masks"
S_REF, S_RECON, S_SHARP = "Reference improvements", "Reconstruction", "Sharpening"
S_LR = "Local regularisation"
S_COMPUTE, S_HELIX = "Compute and records", "Helical"
S_POSEW = "Pose weighting (expert)"
INSERTION_CHOICES = [["best", "Best pose (faster)"],
                     ["final", "Best pose, then one soft final iteration (default)"],
                     ["top4", "4 best poses, weighted"],
                     ["every", "Soft in every iteration (experimental)"]]

TYPES["Refine3D"] = dict(
    name="3D refinement",
    blurb="Refines particle orientations against a map with gold-standard half sets, giving the high-resolution map "
          "and its FSC resolution.",
    needs="Particles, and poses and / or a reference map from a 3D job (e.g. Ab initio 3D).",
    typical="After Ab initio 3D or Multi-model refinement; repeat after CTF refinement / polishing.",
    inputs={"particles": I("Particles", "The particles to refine (e.g. a re-centred extraction at full box)."),
            "poses": I("Starting poses from", "Starting orientations, matched by particle ID. Empty: orientations are "
                                              "found from the reference map alone (global search)."),
            "reference": P_REFERENCE,
            "helix": I("Helical symmetry from", "Optional, for filament segments: a Helical symmetry job (or an older "
                                                "layer-line, scan or search job) whose symmetry you chose on its page. "
                                                "It fills the helical rise, twist and point group (shown under "
                                                "Helical); the sign of the twist stays yours to set.")},
    fields={
        # what a beginner sees (shown under Settings, before the sections)
        "sym": SYM("The symmetry of your particle, your choice: C1 (none), Cn, Dn, T, O or I. It is never applied unless the user states it. With "
                   "too much symmetry the map looks fine but is wrong; check the statistics and the map."),
        "mask": B("Solvent mask", "Where the protein is, so the noise around it does not count. Automatic (the usual "
                                  "choice): made from the map every iteration below 15 Å. Static: made once from the "
                                  "starting map. None: only a soft sphere. Or a Create mask job / .mrc file, for example "
                                  "when the automatic one cuts off a weak domain.",
                  choices=MASK3D_CHOICES, free=True, job_types=MASK_JOBS),
        "membrane": F("Membrane or flexible particle", "Auto (default): once the half maps pass 6 Å, each half "
                                                       "measures in its own map how much of the solvent mask holds "
                                                       "density without signal (a detergent micelle, a nanodisc, a "
                                                       "flexible domain); a half with 20 % or more weights that part "
                                                       "down in its own alignment reference (graded mask, floor 0.6) "
                                                       "and aligns in a 2x wider band for the rest of the run "
                                                       "(without local_reg: the wider band alone). The "
                                                       "job page says what each half measured and decided. On: the "
                                                       "graded mask and a 2x wider "
                                                       "alignment band from the start, as Membrane or flexible. Off: "
                                                       "neither. Settings you change yourself are kept.",
                      choices=[["auto", "Auto (measured in the run)"], ["on", "On"], ["off", "Off"]],
                      section=S_LR),
        "membrane_mask_band": F("Membrane weighting roll-off (x resolution)", "Above 0: what the micelle weighting "
                                "of Membrane or flexible particle removes is added back at low frequencies through a "
                                "Gaussian low-pass whose amplitude is 1/2 at 1 / (this x the current resolution) - a "
                                "gradual roll-off on both sides of that frequency, not a cutoff - so the micelle keeps "
                                "part of its outline in the alignment. 0 (default): the weighting at every frequency. "
                                "Experimental: in development; 2 raised the band-1 map-model FSC on one of seven "
                                "evaluation sets (a small receptor complex in a micelle), lowered it on three and left "
                                "it unchanged on three. The Refine3D wiki page has the measurements.",
                                section=S_LR),
        # (2: raised on EMPIAR-10309, lowered on TMEM16F (10279); held out: lowered on the 26S proteasome and HCN1, CNGA1 /
        # RNA polymerase / CB1 unchanged - docs/wiki/refine3d.md, "membrane_mask_band")
        # (measured: docs/local-regularisation.md)
        "local_reg": B("Local regularisation", "Weights each region of the reference band by band by its own "
                                               "signal-to-noise ratio, measured from that half map alone (no "
                                               "comparison of filtered maps with an independent map). For particles "
                                               "with a disordered part (Membrane or flexible)."),
        "reference_class": B("Reference class", "When the reference (or poses) job has several classes or models: "
                                                "which class map to start from (1-based; the page shows the classes to "
                                                "click). 0: the class most of the particles are in."),
        "classes": CLASSES,
        # Symmetry and starting map
        "helix": F("Helical symmetry job", "The job (number) whose chosen helical symmetry fills the helical rise, "
                                           "twist and point group: set by the Helical symmetry from input.",
                   section=S_START),
        "reference_map": F("Reference map file", "Start from this .mrc map instead of the reference job's. It is "
                                                 "low-passed to the starting resolution. If it is in another frame than "
                                                 "the poses, add global search iterations.", section=S_START),
        "start_particles": F("Particles for a start map", "Without poses and without a reference (particles straight "
                                                           "from Extract or a selection): the refinement first makes a "
                                                           "map ab initio from this many particles at random (0: all), "
                                                           "then every particle searches all orientations against it. "
                                                           "Its hand is arbitrary.", section=S_START),
        "align_symmetry": F("Align map to symmetry axes", "When the symmetry differs from the starting job's: first "
                                                          "turn the map and the poses so the symmetry axes lie where "
                                                          "this program expects them (n-fold on z, 2-fold on x). Leave "
                                                          "on.", section=S_START),
        "symmetry_check": F("Check the symmetry axes", "With Align map to symmetry axes: first centre the start "
                                                        "map on its symmetry axes, then check that they hold. If they "
                                                        "do not, two iterations run without symmetry and the check is "
                                                        "repeated. If the axes still fail, the job warns you and "
                                                        "imposes your symmetry in the best frame found. Leave on.", section=S_START),
        "sym_relax": F("Relax the symmetry", "For a particle that is nearly symmetric (one subunit changed, a protein "
                                             "bound to one site): after the refinement with the symmetry above, more "
                                             "iterations reconstruct without it (or with the smaller group below), "
                                             "and each particle may move to whichever symmetry copy of its pose fits "
                                             "its images best. The half sets break the symmetry each on their own "
                                             "and are then brought into one frame. These iterations take as many "
                                             "times longer as the symmetry has copies.", section=S_START),
        "relax_iters": F("Relaxed iterations", "Iterations after the symmetric refinement in which the symmetry is "
                                               "relaxed (5 to 10).", section=S_START),
        "relax_folds": F("Relaxation: held-out scoring (folds)", "From the second relaxed iteration each particle's symmetry "
                                                                 "copy (or each segment's register) is chosen against maps "
                                                                 "made without its share of the particles, so its own noise "
                                                                 "cannot hold it in place. 0: off; -1: automatic (4 for "
                                                                 "helical relaxation, off for point groups).",
                         section=S_START),
        "relax_to": F("Symmetry kept", "The part of the symmetry that holds in the relaxed maps: C1 for none, or a "
                                       "smaller group whose axes are among the symmetry's (C2 of D2: the 2-fold about "
                                       "z).", section=S_START),
        "search_new": F("Particles without poses search", "On: particles that have no pose in the poses job join the "
                                                          "refinement, each first searching all orientations (a "
                                                          "selection that has grown since, as in a live session, or the "
                                                          "particles an ab initio job did not use: on by default then). "
                                                          "Off: they are left out. At the poses of an ab initio job "
                                                          "given a subset of these particles (a random draw, a "
                                                          "refinement's particles, chosen classes), only that subset "
                                                          "joins.", section=S_START),
        # Resolution and speed
        # (beta-gal: 2.36 A at 320 px fits with pad 2)
        "max_res_a": F("Highest resolution loaded (Å)", "How much of each particle image is kept in memory. 0: "
                                                        "everything, up to Nyquist. A coarser value saves memory and "
                                                        "time. Keep it finer than the resolution you expect. If the "
                                                        "log says pad 1, load a little coarser.",
                       section=S_SPEED),
        "n_iter": F("Iterations", "The most iterations of pose search and reconstruction; the run stops earlier once "
                                  "the poses have settled.", section=S_SPEED),
        "res_start_a": F("Starting resolution (Å)", "Resolution of the first alignment; the reference is low-passed to "
                                                    "it. 0: the reference job's resolution (at least 8 Å), or "
                                                    "without a poses job 30 Å (see Search start); halves made again "
                                                    "at the poses start from 18 Å or coarser. Coarser if the start "
                                                    "may be wrong.",
                         section=S_SPEED),
        # (beta-gal 3.70 -> 3.93 A unmasked with pad 1)
        "pad": F("Padding", "How finely the 3D Fourier volumes are sampled. Automatic uses 2 when it fits on the GPU, "
                            "else 1. Pad 1 uses an eighth of the memory and lowers the unmasked FSC "
                            "resolution.", section=S_SPEED,
                 choices=[[0, "Automatic"], [1, "1 (less memory)"], [2, "2 (more accurate)"]]),
        # Pose search
        "n_local": F("Local search width", "How far each particle's orientation may move in one iteration, in angular "
                                           "steps either side. Larger searches further and is slower.", section=S_POSE),
        "prior_deg": F("Orientation prior (°, sigma)", "A Gaussian prior on each particle's orientation about its "
                                                       "starting pose, added to every score of the local search. 0: "
                                                       "none. With symmetry copies searched, measured to the nearest "
                                                       "copy of the starting pose. Needs starting poses (no global "
                                                       "search).", section=S_POSE),
        "prior_a": F("Shift prior (Å, sigma)", "A Gaussian prior on each particle's shift about its starting shift. 0: "
                                               "none.", section=S_POSE),
        "relax_sym": F("Search symmetry copies (group)", "A point group the particle nearly has, as you know it (e.g. D2 "
                                                         "for a tetramer with one subunit changed): every local search "
                                                         "also tries each symmetry copy of every pose, so an asymmetric "
                                                         "feature can move a particle to the copy that fits it. Empty: "
                                                         "off. The search takes as many times longer as the group has "
                                                         "copies.", section=S_POSE),
        # (a 1.95 A apoferritin set gained a little with 0.25 deg at 1.6 times the time; a 2.95 A beta-galactosidase set
        # lost a little, and auto stays at 0.5 deg there)
        "min_step_deg": F("Finest angular step (°)", "The smallest angular step; the step halves as the poses settle "
                                                     "down to it. auto: 0.5°, and one halving finer (0.25°) when the "
                                                     "orientations at 0.5° are more precise than the grid (the median "
                                                     "particle's pose posterior narrower than 0.4 steps); the finer "
                                                     "step costs about 1.6 times the time. A number fixes the step; "
                                                     "coarser (1.3°) for particles that reach only ~5 Å. auto keeps "
                                                     "the starting step where the posterior does not measure the "
                                                     "data's precision: helical priors, view limits, orientation "
                                                     "priors, and multi-model refinement's classification (there only "
                                                     "its per-class refinement can go finer). The job's summary says "
                                                     "which step it used and why.",
                          choices=[["auto", "auto (default)"], ["0.5", "0.5"], ["0.25", "0.25"], ["1.3", "1.3"]],
                          free=True, section=S_POSE),
        "subpixel": F("Sub-pixel shifts", "Shifts finer than half a pixel. No extra time; leave on.", section=S_POSE),
        "global_iters": F("Global search iterations", "The first iterations also search all orientations, for starting "
                                                      "poses with errors. Without a poses job at least 2 run anyway.",
                          section=S_POSE),
        "global_res_a": F("Global search resolution (Å)", "Resolution of that search (never finer than the current one).",
                          section=S_POSE),
        "global_method": F("Global search method", "grid: every orientation scored over the whole band. beam: a "
                                                   "multiresolution beam search - every orientation screened at low "
                                                   "resolution, a fixed number of the best distinct poses refined "
                                                   "through finer steps and bands to the search's resolution, and "
                                                   "every particle takes the pose found. Faster than grid for large "
                                                   "boxes or symmetric particles.",
                           choices=[["grid", "Grid"], ["beam", "Beam"]], section=S_POSE),
        "global_low_weight": F("Low-resolution weight", "Beam search: weight of the band coarser than 10 Å when "
                                                        "choosing among the refined candidates (1: the likelihood).",
                               section=S_POSE),
        "anneal_iters": F("Annealed multi-pose iterations", "In the first this many iterations every particle is "
                          "inserted at its best distinct poses over all orientations and shifts, weighted by their "
                          "likelihood at a raised temperature, and stays at them to the final map, so a particle "
                          "without one clear pose is not committed to one. 0: off, except in a refinement from a map "
                          "alone whose poses are not decided after its first iteration (then from the second to the "
                          "one before the last); 1 is the recommended setting.",
                          section=S_POSE),
        "anneal_k": F("Annealed poses per particle", "Distinct candidate poses kept per particle in the annealed "
                      "iterations.", section=S_POSE),
        "anneal_t_start": F("Annealing start temperature", "Temperature of the first annealed iteration; it falls to the "
                            "end temperature in the last. Higher: poses that fit less well share more of the "
                            "particle.", section=S_POSE),
        "anneal_t_end": F("Annealing end temperature", "Temperature of the last annealed iteration and of the kept "
                          "poses afterwards. 2 is the temperature of the pose marginalisation; higher keeps a particle "
                          "shared among poses that fit less equally.", section=S_POSE),
        "anneal_hold": F("Keep the annealed poses to the end", "After the annealed iterations each particle stays "
                         "inserted at its remaining candidate poses with their weights, in every later iteration and "
                         "in the final map.", section=S_POSE),
        "anneal_shift_a": F("Annealed shift range (Å)", "How far from the stored shift the annealed iterations look for "
                            "another centre of a particle. 0: only within a few Å.", section=S_POSE),
        "anneal_policy": F("Annealing policy", "The annealed iterations' inner settings. 2: the current ones (the "
                           "other candidates' insertions kept between reconstructions, no rescues beside the search, a "
                           "sample probe that turns the option off for decided sets). 1: every candidate inserted at each "
                           "reconstruction, rescues beside the search, no sample probe. A job whose policy was not recorded asks for a choice here.",
                           choices=[[2, "2 (default)"], [1, "1 (without them)"]], section=S_POSE),
        "active_set": F("Active set share", "Once the poses have settled at the finest angular step, each further pass "
                        "first searches this share of the particles and updates the half maps with them alone; the "
                        "others are searched only when that raised the half maps' FSC, otherwise the poses count as "
                        "converged. 0: off, every pass searches every particle (sets of 50,000 or more: large_set).", section=S_POSE),
        # (on CB1 the map fitted a model slightly worse)
        "coarse_sample": F("Coarse iterations on a sample", "The iterations before the last rescue (from a map: 1 to "
                           "3, aligned at 30 to 10 Å) search and reconstruct from a random sample of this many "
                           "particles; the others keep the start search's poses until the rescue iteration, which "
                           "searches every particle. 0: off. Saves 5-8 % of the time on 90,000-150,000 particles; the "
                           "map can fit a model slightly worse.", section=S_POSE),
        "large_set": F("Large-set schedule", "auto: sets of 50,000 particles or more refine with an active set "
                       "share of 0.25 when the active set share is 0. on: at any size (the active set still needs "
                       "30,000 particles, one model and no Ewald correction, helical symmetry, search limits or pose "
                       "priors). off: as set. The job's summary says whether it ran.",
                       choices=[["auto", "auto (default)"], ["on", "on"], ["off", "off"]], section=S_POSE),
        "global_shift_a": F("Global search shift range (Å)", "Without a poses job: how far from the box centre the first "
                                                             "search tries shifts. 0: a tenth of the particle diameter.",
                            section=S_POSE),
        # (hemoglobin, 64 kDa, against the model: from an InitialModel job 9.86 -> 7.99 A; beta-gal, CB1 unchanged)
        "search_res_elements": F("Search start (resolution elements)",
                                 "Without a poses job, from a map reconstructed from particles (a refinement, "
                                 "ab initio model, 3D class, Reconstruct, Sharpen or density modification job): the "
                                 "first search over all orientations and the first iteration work at the particle "
                                 "size divided by this number (between 8 and 30 Å), when that job reports a "
                                 "resolution 1.5 times finer. 0, a map file, an imported or model map, or particles "
                                 "without a known size: 30 Å. Matters for small particles, which at 30 Å show "
                                 "almost no features.", section=S_POSE),
        **_view_fields(S_POSE),
        # (HCN1 4.62 -> 4.38 A, 196 -> 319 s)
        "rescue_frac": F("Rescue worst-fitting share", "The share of worst-fitting particles searched again over all "
                                                       "orientations and a wide shift range; a new pose is kept when "
                                                       "it fits clearly better. Helps particles stuck off-centre in a "
                                                       "wrong view and costs time (about 1.6 times). 0: off.",
                         section=S_POSE),
        "rescue_iters": F("Rescue iterations", "The iterations (counted from 1) that rescue.", section=S_POSE),
        "rescue_shift_a": F("Rescue shift range (Å)", "How far (plus or minus) the rescue search tries shifts.",
                            section=S_POSE),
        "rescue_res_a": F("Rescue resolution (Å)", "Resolution of the rescue's search over all orientations.",
                          section=S_POSE),
        "rescue_topk": F("Rescue candidates", "How many of the rescue search's best poses are checked at finer "
                                              "resolution. 1: only the best (slower, and found no more).",
                         section=S_POSE),
        # (7: +0.006 to +0.012 map-model FSC on HCN1 / CB1 / INX-6)
        "late_rescue_iters": F("Late rescue iterations", "Iterations (counted from 1) that search again over all "
                                                         "orientations and keep a new pose only if it fits better at "
                                                         "the current resolution. Finds more right poses at 1.2-1.6 "
                                                         "times the time. Empty: none, except a start from a map "
                                                         "alone with Late rescues from a map on.", section=S_POSE),
        "late_rescue_auto": F("Late rescues from a map",
                              # (MAP_START_LATE_RESCUE: with insertion final +0.012 to +0.059 map-model on 12 of 14 sets)
                              "Off by default. When on, with no late rescue iterations set, a refinement that starts "
                              "from a map alone (no poses) searches again over all orientations at iterations 5 and "
                              "7, deciding at the current resolution: slightly better maps at 1.4 to 3 times the "
                              "time. Refinements from poses do not.", section=S_POSE),
        "late_rescue_frac": F("Late rescue share", "Share of the worst-fitting particles each late rescue searches "
                                                   "(0.3: a third of the time, most of the gain).", section=S_POSE),
        "noise_start": F("Noise from the images at the start", "The first search's frequency weights from the images' "
                                                               "background power instead of equal weights. "
                                                               "Experimental: off by default.", section=S_POSE),
        "noise_model": F("Noise model", "How the frequencies are weighted in the alignment. Leave at the default; white "
                                        "is for diagnosis only.", section=S_POSE,
                         choices=[["residual", "From the residuals (default)"], ["white", "White (diagnostic)"]]),
        # Masks
        "diameter_a": F("Particle diameter (Å)", "Diameter of the soft circle on the images during the alignment (the "
                                                 "reconstruction uses the whole box). 0: from the particle size given "
                                                 "at extraction.", section=S_MASK),
        "mask_tighten": F("Tighten the automatic mask", MASK_TIGHTEN_HELP, section=S_MASK, choices=MASK_TIGHTEN_CHOICES),
        # Local regularisation
        "local_reg_noise": F("Noise level", "fsc: the noise inside the mask, from the masked half map and the FSC "
                                            "(the noise is higher inside the particle than in the solvent). solvent: "
                                            "the half map outside the mask.", section=S_LR,
                             choices=[["fsc", "Inside the mask, from the FSC"], ["solvent", "From the solvent"]]),
        "local_reg_window": F("Window (wavelengths)", "The window each band's local power is measured over, in "
                                                      "wavelengths of that band.", section=S_LR),
        "local_reg_power": F("Gain exponent", "Gain (2 s / (1 + 2 s)) to this power, s the local half-map SNR: 1 the "
                                              "Wiener weight of the two halves' average, 0.5 the uniform reference's "
                                              "weighting.", section=S_LR),
        "local_reg_kappa": F("Noise margin (standard errors)", "Standard errors of the local power left out before "
                                                               "the SNR, so that noise alone is weighted ~0.",
                             section=S_LR),
        "local_reg_rho_max": F("Density-modified SNR gain (max)", "With density-modified references: the largest SNR "
                                                                  "gain of the reference's weight over the images' FSC "
                                                                  "credited to a band.", section=S_LR),
        "local_reg_gain": F("Gain curve", "wiener: the Wiener-type gain of the local SNR; hard: each band kept whole "
                                          "where the local SNR supports it. Experimental.", section=S_LR,
                            choices=[["wiener", "Wiener (default)"], ["hard", "Kept or dropped (experiment)"]]),
        "local_reg_mask_floor": F("Graded alignment mask", "Below 1: the references' mask is weighted by each "
                                                           "region's signal fraction, down to this floor. Experimental.",
                                  section=S_LR),
        "noise_groups": F("Noise spectra per micrograph", "micrograph: the local search weights each particle's "
                                                          "frequencies by its micrograph's own noise spectrum. "
                                                          "Membrane or flexible sets it.", section=S_POSE,
                          choices=[["off", "One spectrum (default)"], ["micrograph", "Per micrograph"]]),
        "align_res_factor": F("Alignment band factor", "Aligns to this factor times the usual band beyond the current "
                                                       "resolution (Membrane or flexible: 2).", section=S_POSE),
        "local_reg_stats": F("Statistics of density-modified references", "raw: the gains from the raw half map, its "
                                                                           "SNR scaled up by the modification's own "
                                                                           "gain; modified: from the modified map "
                                                                           "itself, its noise from its weight.",
                             section=S_LR, choices=[["raw", "Raw half map"], ["modified", "Modified map"]]),
        # Reference improvements
        "ref_denmod": F("Density-modified references (RefineX)", "Each half set aligns against its own half map after "
                                                                 "density modification (solvent flattening and a "
                                                                 "density histogram prior), every iteration. Each half "
                                                                 "is modified from its own data alone: its noise from "
                                                                 "a split of its own particles, set to the level the "
                                                                 "global FSC gives. The maps and their FSC still come "
                                                                 "from the images alone; judge by a model. Each "
                                                                 "iteration adds one back-projection of the particles "
                                                                 "and a few seconds.", section=S_REF),
        "ref_denmod_from_a": F("Start below (Å)", "Density-modified references once the map is finer than this.",
                               section=S_REF),
        "ref_denmod_strength": F("Strength", "1: the reference is the modified map; 0.5: halfway between the map and the "
                                             "modified map.", section=S_REF),
        # Reconstruction
        "insertion": B("How particles go into the map",
                       # (soft final: +0.001 to +0.026 map-model FSC on eleven data sets, never lower; 4 best poses:
                       # beta-gal +0.006; soft in every iteration: worse than the best pose on simulated data)
                       "Best pose: each particle at its single best orientation. Soft final iteration (the default): "
                       "after the refinement has converged, one more iteration puts each particle in at all its likely "
                       "orientations, weighted by their probability; this usually raises the agreement with an atomic "
                       "model and makes the job 1.2 to 1.8 times as long. 4 best poses: weighted, in every "
                       "iteration (about 1.4 times the time). Soft in every iteration: experimental. The detailed "
                       "values are under Pose weighting (expert); one changed there wins over this choice.",
                       choices=INSERTION_CHOICES),
        # (4 helped beta-gal, flat on INX-6)
        "marginalize": F("Pose marginalisation", "Each particle goes into the map at its this many best local poses, "
                                                 "weighted by their probability, not only at the best one. 0: best "
                                                 "pose only. About 1.4 times the time.", section=S_POSEW),
        "anti_trap": F("Crowded-view pose penalty (experimental)",
                 # (simulated: poses > 10 deg off the truth 0.22 % -> 6-10 %)
                 "Experimental: a prior against poses in crowded viewing directions during the search (0 off, 0.5-2). "
                 "It can bias poses away from a real preferred view.",
                 section=S_POSE),
        "pose_fine": F("Finer local grid (experimental)",
                       # (with soft insertion, 2 raised HCN1's map-model FSC 4.5-3.6 A 0.388 -> 0.415 at 4x the time per
                       # iteration; beta-gal +0.001)
                       "Experimental: the local search grid subdivided this many times inside the same bounds (1: the "
                       "usual grid). 2 costs about 4 times the time per iteration.",
                       section=S_POSEW),
        "pose_window": F("Wider local window (experimental)",
                         # (2 with soft insertion and pose_fine 2: HCN1 0.415 -> 0.455 at 5x the time; out of GPU memory
                         # on 153k beta-gal particles; beta-gal 3,953 +0.002)
                         "Experimental: the local search's half-widths times this, at the same spacing (1: as usual). "
                         "2 costs about 5 times the time and much more GPU memory.",
                         section=S_POSEW),
        "refocus_a": F("Compact refocused box (Å, experimental)",
                       # (HCN1, EMPIAR-10081, from a 333 A extraction at 208 A: map-model FSC 4.0-3.6 A 0.448 vs 0.423
                       # in the 333 A box, in a third of the time; the same 208 A cut without it 0.180)
                       "Experimental: the particle images are multiplied by their CTF, then cut to a box of this size "
                       "(Å) and whitened, and the job works in that box. The CTF spreads high-resolution signal around "
                       "the particle; cut after the multiplication, half of it lies on the particle whatever the "
                       "defocus. 0: off. Give about 1.2-1.3 times the particle size. Not for helical refinements or "
                       "with the Ewald correction.",
                       section=S_RECON),
        "soft_mass": F("Soft insertion (experimental)",
                       # (map-model FSC in refinement: beta-gal +0.007 to +0.019, HCN1 +0.042; on simulated particles
                       # the map moved away from the truth while the half maps agreed better)
                       "Experimental: each particle goes into the map at the fewest local poses holding this share of "
                       "its pose probability (e.g. 0.99), weighted, instead of only its best pose. 0: off. 1.6-6 times "
                       "the time per iteration. The half maps can agree better while the map gets no closer to the "
                       "structure, so check it against a model.",
                       section=S_POSEW),
        "soft_final": F("Soft final iterations",
                        # (one iteration raised the map-model FSC on eleven data sets, +0.001 to +0.026, none lower)
                        "Iterations with soft insertion after the refinement has converged: each particle goes into "
                        "the map at the local poses holding 99 % of its pose probability, weighted, and the final map "
                        "comes from them. 0: off. One iteration usually raises the map-model FSC a little and makes "
                        "the job 1.2 to 1.8 times as long; a second one adds little.",
                        section=S_POSEW),
        # (a share of 0.9 needed about 470 on beta-gal)
        "soft_max": F("Soft insertion: most poses", "At most this many poses per particle.", section=S_POSEW),
        "pose_temperature": F("Pose weight temperature (experimental)",
                              # (3 helped beta-gal +0.004 and lowered HCN1 -0.014)
                              "Experimental: temperature of the soft-insertion and marginalisation weights against the "
                              "full likelihood. 0 keeps the usual 2.", section=S_POSEW),
        # (it helped beta-gal, HCN1 and INX-6 on the model)
        "particle_scale": F("Per-particle contrast scale", "A contrast scale for every particle, used in the search "
                                                           "and the reconstruction. On by default; it adds no "
                                                           "time.", section=S_RECON),
        "particle_weights": F("Per-particle weights (B-factor)",
                              "Weight each particle by how far its high-resolution signal reaches: a relative "
                              "B-factor per particle, fitted against the map of the other quarter of its own half set "
                              "and shrunk toward the population, applied to its CTF in the reconstruction and the "
                              "search. The half maps stay independent. Turns active sets off; one extra "
                              "back-projection and projection pass per iteration. Not with helical refinement or "
                              "several models (turned off, with the reason in the summary).", section=S_RECON),
        "particle_weights_from_a": F("Per-particle weights from (Å)",
                                     "Fit the weights from the first iteration finer than this resolution.",
                                     section=S_RECON),
        # (leaving out 10 % bought nothing on INX-6 or beta-gal)
        "drop_frac": F("Discard worst-fitting fraction", "Share of the worst-fitting particles left out of each "
                                                         "reconstruction (0.1 = 10 %). 0 (default) keeps every "
                                                         "particle; leaving particles out does not usually improve the "
                                                         "map.", section=S_RECON),
        "rebalance": F("Orientation reweighting (experimental)",
                 # (measured: the cFAR rose while the map against the truth got worse)
                 "Experimental: down-weights particles in crowded viewing directions in the reconstruction (0 off, 0.5 "
                 "square root, 1 full). It can make the map worse while the directional FSC (cFAR) rises.",
                 section=S_RECON),
        "wiener": F("FSC regularisation (T)", "Above 0: half maps regularised by their FSC, as RELION does (this is "
                                              "RELION's T; 1 = RELION's default). 0: a fixed small regulariser.",
                    section=S_RECON),
        "regulariser": F("Reconstruction regulariser", "How the half maps are solved: 2 % of each shell's mean weight "
                                                       "(the only one).", section="Reconstruction",
                         choices=[["fixed", "Fixed"]]),
        "ewald": EWALD(S_RECON),
        # (measured neutral or worse)
        "grid_correct": F("Gridding correction", "Corrects the interpolation's fall-off in the 3D spectra. Off by "
                                                 "default: it did not improve maps in tests and can make them "
                                                 "worse. Below pad 2 it is applied whatever this says.",
                          section=S_RECON),
        # Sharpening
        "sharpen": F("Sharpen final map", "Sharpens the final map with this job's own mask (B-factor, masked FSC), as a "
                                          "Sharpen job would. Takes seconds.", section=S_SHARP),
        "local_res": F("Local resolution", "With sharpening: also the local resolution map, to colour the map by.",
                       section=S_SHARP),
        "mtf": F("Detector MTF file", "The detector's MTF (RELION .star, e.g. mtf_k2_300kV.star from relion/data/) used "
                                      "when sharpening. Empty: no MTF correction. auto: the detector from the movies and "
                                      "RELION's curve from a RELION installation (none if not found); ideal: an ideal "
                                      "counting detector (upper bound).", section=S_SHARP,
                 choices=[["", "None"], ["auto", "Automatic"], ["ideal", "Ideal counting detector"]], free=True),
        "mtf_apix": F("MTF pixel size (Å)", "The pixel size the MTF file refers to (the detector's physical pixel, "
                                            "before binning). 0: the map's pixel size.", section=S_SHARP),
        "anisotropic_sharpen": F("Directional sharpening (experimental)",
                 # (measured neutral to worse against the truth)
                 "Experimental: the sharpening filter cone by cone from the directional FSC. Off by default: it can "
                 "make the map worse.",
                 section=S_SHARP),
        # Compute and records
        "gpus": GPUS(section=S_COMPUTE),
        "save_iterations": F("Save per-iteration statistics", "Keeps every iteration's FSC curves and each particle's "
                                                              "angle / shift change and fit per iteration, to check "
                                                              "convergence and find particles that keep jumping.",
                             section=S_COMPUTE),
        "split_seed": F("Half-set split seed (no poses)", "For a refinement from a map without poses: 0 keeps the usual "
                                                          "split (the same particles in the same half on every run); "
                                                          "another number draws another split, to repeat a refinement "
                                                          "as an independent replicate. Refinements from poses keep "
                                                          "their halves unless filaments must be split again.", section=S_COMPUTE, bounds=(0, None)),
        # Helical (its own switch; docs/guide-helical.md)
        "helical_rise_a": F("Helical rise (Å)", "The rise per subunit. Above 0 the refinement is helical: the screw "
                                                "symmetry is imposed on each half map every iteration, the map's z axis "
                                                "is the filament axis, and the poses stay near side views along the "
                                                "traced direction. 0: an ordinary refinement.", section=S_HELIX),
        "helical_twist_deg": F("Helical twist (°)", "The twist per subunit; positive is right-handed (RELION's sign). It "
                                                    "also fixes the hand: a starting map of the other hand is mirrored.",
                               section=S_HELIX),
        "helical_sym": F("Symmetry about the axis", "Rotational (Cn) or dihedral (Dn) symmetry about the filament axis, "
                                                    "besides the screw. Keep Symmetry at C1.", section=S_HELIX,
                         choices=[["C1", "C1 (none)"], ["C2", "C2"], ["C3", "C3"], ["C4", "C4"], ["C5", "C5"],
                                  ["C6", "C6"], ["D1", "D1"], ["D2", "D2"], ["D3", "D3"]], free=True),
        "helical_start": F("Helical start", "Map: the reference's map (C1 refinement or ab initio), its axis put on z "
                                            "and its hand matched to the twist. Lattice: no reference needed - a "
                                            "cylinder carrying the given helical lattice; the segments are searched "
                                            "within the priors first. Cylinder: the same from a featureless cylinder, "
                                            "the half sets joined at first, so no map goes in.", section=S_HELIX,
                           choices=[["map", "The reference map"], ["lattice", "A cylinder with the helical lattice"],
                                    ["cylinder", "A featureless cylinder"]]),
        "helical_search": F("Refine rise and twist", "Searches the rise and twist every iteration, as RELION's helical "
                                                     "symmetry search: within 2 % and 1° of the last values, coarse to "
                                                     "fine, never outside the bounds below; on the mean of the half maps "
                                                     "while they are joined, then on each half map. The values found are "
                                                     "imposed and aligned to in the next iteration. Off: the values given "
                                                     "are kept.", section=S_HELIX),
        "helical_rise_min_a": F("Rise search from (Å)", "Lowest rise the search may reach in the whole run. 0: 3 % below "
                                                        "the rise given.", section=S_HELIX),
        "helical_rise_max_a": F("Rise search to (Å)", "Highest rise the search may reach. 0: 3 % above the rise given.",
                                section=S_HELIX),
        "helical_twist_min_deg": F("Twist search from (°)", "Lowest twist the search may reach in the whole run (same "
                                                            "sign as the twist). 0 for both: 3° either side of the twist "
                                                            "given.", section=S_HELIX),
        "helical_twist_max_deg": F("Twist search to (°)", "Highest twist the search may reach. 0 for both: 3° either "
                                                          "side of the twist given. 0 beside a given bound: 3° from the "
                                                          "twist, but not past 0° (the twist keeps its hand). A result "
                                                          "on a bound is warned about.",
                                   section=S_HELIX),
        "helical_outer_a": F("Filament diameter (Å)", "Outer diameter of the cylinder masks. 0: the filament width of the "
                                                      "Pick job, else the particle diameter.", section=S_HELIX),
        "helical_z_percentage": F("Central part used (fraction)", "The part of the box along the axis the symmetry is "
                                                                  "taken from, and the length of the mask the resolution "
                                                                  "is measured in (RELION's helical_z_percentage).",
                                  section=S_HELIX),
        "helical_tilt_range_deg": F("Tilt range (°)", "How far a segment may tilt out of the image plane (tilt within "
                                                      "90 ± this).", section=S_HELIX),
        "helical_psi_range_deg": F("In-plane range (°)", "How far a segment's direction may move from the traced filament "
                                                         "direction.", section=S_HELIX),
        "helical_shift_a": F("Shift across the axis (Å)", "How far a segment may move across the filament axis from where "
                                                          "it starts; along the axis shifts stay within half a rise.",
                             section=S_HELIX),
        "helical_lock_iters": F("Joined iterations (no map start)", "From a cylinder or the lattice, both half sets "
                                                                    "align to their joint map for this many first "
                                                                    "iterations, then independently. 0: independent from "
                                                                    "the start (their frames then differ and the FSC "
                                                                    "stays low).", section=S_HELIX),
        "helical_lock_res_a": F("Resolution while joined (Å)", "The joint map is low-passed to this.", section=S_HELIX),
        "helical_start_seed": F("Random start (no map start)", "Change it to repeat a cylinder start from other random "
                                                               "rotations: the two maps should agree.", section=S_HELIX),
        "helical_start_seeds": F("Random starts tried (no map start)", "From a cylinder or the lattice, this many random "
                                                                       "starts each run through the joined iterations; "
                                                                       "the one whose segments fit best goes on. 0: 3 "
                                                                       "from a cylinder, 1 from the lattice.",
                                 section=S_HELIX),
        "helical_candidates": F("Candidate symmetries to decide among", "Several symmetries as 'rise / twist [/ sym]; "
                                                                         "...' (Å, °). From a lattice or cylinder start "
                                                                         "each is refined in a trial on part of the "
                                                                         "segments, and the run goes on with the one "
                                                                         "whose segments fit best. A wrong screw of the "
                                                                         "same pitch keeps a good half-map resolution, "
                                                                         "so the resolution does not decide.",
                                section=S_HELIX),
        "helical_register": F("Keep segments in register", "Each iteration, also tries every segment at the place on the "
                                                           "helix its neighbours along the filament predict, and keeps it "
                                                           "when it fits better.", section=S_HELIX),
        "helical_sigma_tilt_deg": F("Tilt prior width (°)", "A soft prior: tilts far from 90° (or from the neighbours', "
                                                            "with smoothing) score lower. 0: off.", section=S_HELIX),
        "helical_sigma_psi_deg": F("Direction prior width (°)", "A soft prior on the in-plane direction about the traced "
                                                                "one (or the neighbours'). 0: off.", section=S_HELIX),
        "helical_sigma_shift_a": F("Shift-across prior width (Å)", "A soft prior on the shift across the axis about the "
                                                                   "start (or the neighbours'). 0: off.", section=S_HELIX),
        "helical_smooth": F("Priors from the neighbours", "Centres the priors above on each segment's neighbours along its "
                                                          "filament instead of 90° / the traced direction / the start.",
                            section=S_HELIX),
        "helical_sigma_phase_deg": F("Lattice phase prior width (°)", "With the neighbours' priors: how far a segment's "
                                                                      "place on the helix may stray from what its "
                                                                      "neighbours predict. 0: off.", section=S_HELIX),
        "helical_relax_k": F("Relax to every k-th subunit", "For a helix whose subunits alternate (two conformations in "
                                                            "turn, a seam, a register): after the helical refinement, "
                                                            "more iterations (Relaxed iterations) impose the screw of "
                                                            "every k-th subunit only, and each segment is placed at "
                                                            "whichever of its k registers fits it, its filament's "
                                                            "segments agreeing. 0: off.", section=S_HELIX),
        "helical_relax_vote": F("Register choice", "filament: one register per filament, its segments' scores added "
                                                   "(the segments' spacing ties them); segment: each segment its own "
                                                   "best.", section=S_HELIX, choices=[["filament", "Per filament"], ["segment", "Per segment"]]),
    })

TYPES["HeteroRefine"] = dict(
    name="Multi-model refinement",
    blurb="Refines several maps at once and sorts the particles among them, to separate conformations or remove "
          "junk with decoy classes.",
    needs="Particles (with poses from a 3D job, or 2D-selected particles without poses) and one reference map per "
          "class.",
    typical="After Ab initio 3D (one or more maps) to clean or split particles; then 3D refinement of the best "
            "class.",
    inputs={"particles": P_PARTICLES,
            "poses": I("Starting poses from", "Starting orientations, matched by particle ID. Empty: the poses of the "
                                              "particles job (a refinement or classification), if it has any. None "
                                              "(or particles without 3D poses, e.g. a selection of 2D classes): every "
                                              "particle searches all orientations and shifts against every reference "
                                              "and starts in the class it fits best (needs Global search first); "
                                              "helical classes: every segment is searched along its filament."),
            "references": I("Reference maps (one per class)", "Pick the maps, one per class: open a job's card to "
                                                              "take one of its class maps, add a map again for another "
                                                              "class from it, and a decoy to catch junk. Helical: "
                                                              "\"lattice\" starts a class from its own rise and "
                                                              "twist, no map needed."),
            "helix": I("Helical symmetry from", "Optional, for filament segments: a Helical symmetry job (or an older "
                                                "layer-line, scan or search job) whose symmetry you chose on its page. "
                                                "It fills the helical rise, twist and point group of every class (shown under "
                                                "Helical); the sign of the twist stays yours to set.")},
    fields={
        "helix": F("Helical symmetry job", "The job (number) whose chosen helical symmetry fills the helical rise, "
                                           "twist and point group of every class: set by the Helical symmetry from input."),
        "references": B("Reference maps (one per class)",
                        "Job numbers (\"12\") or job:class (\"25:2\" = model 2 of an Ab initio job); a map may be "
                        "repeated. \"decoy\" adds a junk class made from the first map with its structure scrambled "
                        "beyond the decoy resolution, which collects particles that fit no structure. Judge the "
                        "classes by their maps, not by the reference they started from."),
        "sym": SYM(),
        "mask": B("Solvent mask", "Per class. Automatic: made from each class's map every iteration below 15 Å. "
                                  "Static: once from each reference. None: soft sphere only. Or a Create mask job "
                                  "number / .mrc path (one mask for all classes).",
                  choices=MASK3D_CHOICES, free=True, job_types=MASK_JOBS),
        "mask_tighten": F("Tighten the automatic mask", MASK_TIGHTEN_HELP + " Per class.",
                          choices=MASK_TIGHTEN_CHOICES),
        "soft": F("Soft assignment", "On: every particle contributes to every class by its probability (RELION). "
                                     "Off: to its best class only. Probabilities are written either way.",
                  section="Classification"),
        "global_search": F("Global search first", "First iteration: every class searches all orientations (needed "
                                                  "when the references are in different frames, e.g. separate ab "
                                                  "initio runs, and for particles without poses). Off: all start "
                                                  "from the given poses.",
                           section="Alignment"),
        "global_res_a": F("Global search resolution (Å)", "Resolution of that first search.", section="Alignment"),
        "search_new": F("Particles without poses search", "On: particles that have no pose in the poses job join, their "
                                                          "poses from the global search (needs Global search first; on "
                                                          "by default for the particles an ab initio job did not use). "
                                                          "Off: they are left out. At the poses of an ab initio job "
                                                          "given a subset of these particles (a random draw, a "
                                                          "refinement's particles, chosen classes), only that subset "
                                                          "joins.", section="Alignment"),
        **_view_fields("Alignment"),
        "decoy_res_a": F("Decoy resolution (Å)", "\"decoy\" references keep the first reference only to this "
                                                 "resolution.", section="Classification"),
        "check_halves": F("Check classes on the half sets", "Reports whether the class differences come back from both "
                                                            "half sets: each half's classes come from its own particles "
                                                            "and references, so their differences from the mean map "
                                                            "correlate between the halves only if they are in the "
                                                            "data. No extra run, except with final classes: then each "
                                                            "half set is classified again on its own, as Class3D's "
                                                            "check does.", section="Classification"),
        "helical_rise_a": F("Helical rise per class (Å)", "One value, or one per class in the order of the reference "
                                                          "maps (\"4.75, 2.37\"). Above 0 the classes are helical: "
                                                          "each class map gets its own screw symmetry every iteration "
                                                          "and the segments stay near side views along their filament. "
                                                          "Your choice: never guessed.", section=S_HELIX),
        "helical_twist_deg": F("Helical twist per class (°)", "One value, or one per class; positive is right-handed "
                                                              "(RELION's sign).", section=S_HELIX),
        "helical_sym": F("Symmetry about the axis per class", "Cn or Dn per class (one value: every class); empty: "
                                                              "C1. Keep Symmetry at C1.", section=S_HELIX),
        "helical_outer_a": F("Filament diameter per class (Å)", "Outer diameter of each class's cylinder masks. 0 / "
                                                                "empty: the filament width of the Pick job.",
                             section=S_HELIX),
        "helical_z_percentage": F("Central part used (fraction)", "The part of the box along the axis the symmetry is "
                                                                  "taken from and the resolution measured in.",
                                  section=S_HELIX),
        "helical_search": F("Refine rise and twist", "Searches each class's rise and twist every iteration, each half "
                                                     "set on its own, within 3 % and 3° of the values given.",
                            section=S_HELIX),
        "helical_tilt_range_deg": F("Tilt range (°)", "Tilt within 90 ± this.", section=S_HELIX),
        "helical_psi_range_deg": F("In-plane range (°)", "How far a segment's direction may move from the traced "
                                                         "direction.", section=S_HELIX),
        "helical_shift_a": F("Shift across the axis (Å)", "How far a segment may move across the axis.",
                             section=S_HELIX),
        # (in tests Filament put every segment right where single segments got 96 %)
        "helical_classes": F("One class per", "Filament: all segments of a filament go to one class (their evidence "
                                              "added up). Stretch: a stretch of filament (its length below) gets one "
                                              "class, so a filament may change along its length. Segment: each segment "
                                              "on its own.", section=S_HELIX,
                             choices=[["filament", "Filament"], ["window", "Stretch of filament"],
                                      ["segment", "Segment"]]),
        "helical_class_window_a": F("Stretch length (Å)", "For one class per stretch: its length along the "
                                                          "filament.", section=S_HELIX),
        "helical_lock_iters": F("Joined iterations (lattice start)", "With lattice references, both half sets of a "
                                                                     "class align to their joint map for this many "
                                                                     "first iterations (a lattice has no direction: "
                                                                     "without it each half chose its own).",
                                section=S_HELIX),
        "class_diff": F("Filter class differences", "Each class's reference is the classes' mean plus its difference "
                                                    "from the mean, filtered by that difference's own half-set FSC. "
                                                    "Off: the classes' own half maps.", section="Classification"),
        "n_iter": F("Iterations", "Number of iterations.", section="Alignment"),
        "res_start_a": F("Starting resolution (Å)", "Resolution of the first alignment and class comparison.",
                         section="Alignment"),
        "n_local": NLOCAL,
        "drop_frac": DROP,
        "max_res_a": MAXRES,
        "diameter_a": DIAM_3D,
        "seed": F("Random seed", "Seed of the noise added to repeated references, so copies of one map can diverge.",
                  section="Other"),
        **SHARPEN,
        "save_iterations": SAVE_ITERS,
        "gpus": GPUS(),
    })

TYPES["Class3D"] = dict(
    name="3D classification",
    blurb="Sorts particles into several 3D classes at fixed consensus poses (no alignment), optionally focused on a "
          "masked region.",
    needs="Particles and their consensus poses from a 3D refinement.",
    typical="After a consensus 3D refinement, to separate states; use a focus mask for a variable region.",
    inputs={"particles": P_PARTICLES,
            "poses": I("Consensus poses from", "The consensus orientations and shifts (kept fixed), matched by "
                                               "particle ID."),
            "reference": I("Consensus map", "Used for the consensus start and for signal subtraction. Empty: the "
                                            "poses job's map."),
            "helix": I("Helical symmetry from", "Optional, for filament segments: a Helical symmetry job (or an older "
                                                "layer-line, scan or search job) whose symmetry you chose on its page. "
                                                "It fills the helical rise, twist and point group (shown under "
                                                "Helical); the sign of the twist stays yours to set.")},
    fields={
        "helix": F("Helical symmetry job", "The job (number) whose chosen helical symmetry fills the helical rise, "
                                           "twist and point group: set by the Helical symmetry from input."),
        "reference_class": B("Reference class", "When the reference (or poses) job has several classes or models: "
                                                "which class map to start from (1-based; the page shows the classes to "
                                                "click). 0: the class most of the particles are in."),
        "n_classes": B("Number of classes", "How many 3D classes."),
        "mask": B("Focus mask", "A Create mask job number or .mrc path: only the masked region is compared. Empty: "
                                "the whole particle.", choices=[["", "None (whole particle)"]], free=True,
                  job_types=MASK_JOBS),
        "res_a": B("Classification resolution (Å)", "Particles are compared with the classes only up to this "
                                                    "resolution (RELION's E-step limit); the maps are reconstructed "
                                                    "finer."),
        "sym": SYM("Point-group symmetry imposed on the class maps (never applied unless the user states it)."),
        "classes": CLASSES,
        "sym_expand": F("Symmetry expansion", "E.g. \"D2\": every particle is classified at each of its "
                                              "symmetry-related poses independently, to classify one subunit of a "
                                              "symmetric particle. Empty: none.", section="Focused classification",
                        choices=SYM_CHOICES[1:], free=True),
        "relax_sym": F("Relaxed symmetry", "E.g. \"D2\": a symmetric particle whose state is asymmetric (one bound "
                                           "partner, one changed subunit): each particle is compared with every class "
                                           "at each of its symmetry-related poses, the copy is marginalised and the "
                                           "class maps stay C1. For poses refined with that symmetry, or that put the "
                                           "state at a random copy. The imposed symmetry stays C1; not with "
                                           "symmetry expansion or symmetry copies as input. Empty: none.",
                       section="Focused classification", choices=SYM_CHOICES[1:], free=True),
        "subtract": F("Subtract outside the mask", "With a focus mask: subtract the consensus map outside the mask "
                                                   "from every particle before comparing. Turn off for particles "
                                                   "that are already subtracted.", section="Focused classification"),
        "init": F("Starting classes", "How the classes start: from the main directions of variability of the particles "
                                      "(recommended), random particle subsets (RELION), or the consensus map with "
                                      "noise.", section="Classification",
                  choices=[["variability", "Variability (recommended)"], ["random", "Random subsets"],
                           ["consensus", "Consensus map + noise"]]),
        "reg_t": F("Regularisation (T)", "RELION's T: larger trusts the data more, giving more detail but more "
                                         "overfitting of small classes.", section="Classification"),
        "soft": F("Soft assignment", "On: every particle contributes to every class by its probability (RELION). Off: "
                                     "to its best class only (recommended).", section="Classification"),
        "class_priors": F("Class priors", "The classes' populations as prior probabilities, updated every iteration. "
                                          "Auto: held equal for symmetry copies (a partner at one of the sites is in "
                                          "one copy in n, and the populations would pull those copies into the "
                                          "largest class), used otherwise.", section="Classification",
                          choices=[["auto", "Auto (recommended)"], ["on", "On"], ["off", "Off (equal)"]]),
        "loo_folds": F("Held-out folds", "Each particle is compared with class references made without its own "
                                         "fold of the particles, so its own noise does not favour its class. 0: "
                                         "references from every particle. Without a focus mask only.",
                       section="Classification"),
        "diff_filter": F("Filter class differences", "Each class's reference is the classes' mean plus its "
                                                     "difference from the mean, filtered by that difference's own "
                                                     "half-set FSC. Off: the class's own map. Without a focus mask "
                                                     "only.", section="Classification"),
        "split_merge": F("Split and merge moves", "With held-out folds and 3 or more classes: up to this many moves "
                                                  "after the classification, merging the two closest classes or "
                                                  "splitting a class that holds two populations, each kept only when "
                                                  "the particles fit better held out. 0: none.",
                         section="Classification"),
        "n_iter": F("Maximum iterations", "Stops earlier once fewer than 0.5 % of the particles change class.",
                    section="Classification"),
        "check_halves": F("Check classes on the half sets", "Also classify each half set of particles on its own and "
                                                            "report whether the class differences come back in both "
                                                            "(classes split from one population by noise do not). "
                                                            "About twice the classification time.",
                          section="Classification"),
        "halves_own_subtraction": F("Half-set check: each half subtracts its own map",
                                    "With a focus mask and subtraction: each half set's check subtracts the "
                                    "consensus half map made from that half alone, so the two checks share no "
                                    "noise. Off: both subtract the full consensus map (as jobs made before this "
                                    "setting existed).", section="Classification"),
        "var_res_a": F("Starting classes from (Å)", "The variability start finds its directions of variability "
                                                    "from the frequencies to this resolution only (the comparison "
                                                    "stays at the E-step resolution), so a state held by few "
                                                    "particles is not lost among the noise's directions. 0, or a "
                                                    "value not coarser than the E-step resolution: the E-step "
                                                    "resolution.",
                  section="Classification"),
        "helical_rise_a": F("Helical rise (Å)", "For filament segments at the poses of a helical refinement: the "
                                                "screw symmetry imposed on every class map (e.g. the refinement's). 0: "
                                                "not helical. For classes with different rises or twists use "
                                                "Multi-model refinement.", section=S_HELIX),
        "helical_twist_deg": F("Helical twist (°)", "Positive is right-handed (RELION's sign).", section=S_HELIX),
        "helical_sym": F("Symmetry about the axis", "Cn or Dn about the filament axis. Keep Symmetry at C1.",
                         section=S_HELIX, choices=[["C1", "C1 (none)"], ["C2", "C2"], ["C3", "C3"], ["C4", "C4"],
                                                   ["D1", "D1"], ["D2", "D2"]], free=True),
        "helical_outer_a": F("Filament diameter (Å)", "Outer diameter of the cylinder masks. 0: the filament width of "
                                                      "the Pick job.", section=S_HELIX),
        "helical_z_percentage": F("Central part used (fraction)", "The part of the box along the axis the symmetry is "
                                                                  "taken from and the resolution measured in.",
                                  section=S_HELIX),
        "helical_classes": F("One class per", "Filament: all segments of a filament go to one class. Stretch: a "
                                              "stretch of filament (its length below). Segment: each on its own.",
                             section=S_HELIX, choices=[["filament", "Filament"], ["window", "Stretch of filament"],
                                                       ["segment", "Segment"]]),
        "helical_class_window_a": F("Stretch length (Å)", "For one class per stretch: its length along the filament.",
                                    section=S_HELIX),
        "max_res_a": F("Highest resolution loaded (Å)", "Finest resolution of the particles loaded and of the final "
                                                       "maps and FSC. 0: Nyquist.", section="Resolution"),
        "diameter_a": DIAM_3D,
        "seed": SEED,
        **SHARPEN,
        "gpus": GPUS(),
    })

TYPES["LocalRefine"] = dict(
    name="Local refinement",
    blurb="Refines a masked region of the particle with small searches around the existing poses, rotating about "
          "a fulcrum (by default the mask's centre): a focused refinement of one part of the particle.",
    needs="Particles, their poses from a 3D refinement and a focus mask.",
    typical="After a consensus 3D refinement, on subtracted particles (a Particle subtraction job, or 'Subtract the "
            "rest' here) to improve a flexible region. Combine several regions with Map tools → composite.",
    inputs={"particles": I("Particles", "The particles (e.g. a Particle subtraction job's)."),
            "poses": I("Starting poses from", "Starting orientations (a Symmetry expansion: every copy)."),
            "mask": I("Focus mask", "A Create mask job around the region to refine."),
            "reference": P_REFERENCE},
    fields={
        "reference_class": B("Reference class", "When the reference (or poses) job has several classes or models: "
                                                "which class map to start from (1-based; the page shows the classes to "
                                                "click). 0: the class most of the particles are in."),
        "sym": SYM("Symmetry imposed on the focused region (C1 for symmetry-expanded copies). Its axes go through "
                   "the box centre, so a fulcrum off them is moved onto them."),
        "fulcrum": B("Fulcrum (rotation centre)", "The point the region turns about. Mask centre (default): the focus "
                                                  "mask's centre of mass. Box centre. A point: x, y, z in Å from the "
                                                  "map's corner (as ChimeraX shows a map at the origin; add 'px' for "
                                                  "voxels) - click 'Pick on the map' to place it. Or 'mask NNN': the "
                                                  "centre of another Create mask job's mask, e.g. a hinge.",
                     choices=[["mask", "Mask centre"], ["box", "Box centre"]], free=True),
        "max_angle_deg": B("Maximum rotation (°)", "Orientations are searched only within this angle of the input "
                                                   "pose."),
        "max_shift_a": B("Maximum shift (Å)", "The fulcrum's position in the image is searched only within this "
                                              "distance of its input position."),
        "subtract": B("Subtract the rest", "Subtract the consensus map outside the focus mask from the particles "
                                           "first (in memory, as a Particle subtraction job does). Skipped for "
                                           "particles that are already subtracted and for symmetry-expanded copies "
                                           "(use a Particle subtraction job for those)."),
        "prior": B("Pose priors", "Gently penalise orientations and shifts far from the input pose (Gaussian priors "
                                  "on the change), on top of the hard limits above."),
        "prior_angle_deg": F("Rotation prior width (°)", "Standard deviation of the rotation prior. The default (1°; "
                                                         "0.5° and 0.5 Å for symmetry-expanded copies) keeps a rigid "
                                                         "region near its consensus pose; raise it to the motion you "
                                                         "expect of a flexible region (e.g. 5-10°). 0: a third of the "
                                                         "maximum rotation.",
                             section="Search limits and priors"),
        "prior_shift_a": F("Shift prior width (Å)", "Standard deviation of the shift prior (default 1 Å). 0: a third of "
                                                    "the maximum shift.", section="Search limits and priors"),
        "recentre_angles": F("Re-centre rotations each iteration", "Centre the rotation prior and limit on the "
                                                                    "current pose every iteration instead of the "
                                                                    "input pose (poses can drift further; keep the "
                                                                    "priors on).", section="Search limits and priors"),
        "recentre_shifts": F("Re-centre shifts each iteration", "The same for the shift prior and limit.",
                             section="Search limits and priors"),
        "prior_centre": F("Priors about", "Input: this job's input poses. Origin: the poses the first local refinement "
                                         "of a chain started from, so a refinement restarted from another one's poses "
                                         "keeps the same priors.", section="Search limits and priors",
                          choices=[["input", "Input poses"], ["origin", "Origin of the chain"]]),
        "mask": F("Focus mask during refinement", "Static: the mask as given. Dynamic: made from the region's map "
                                                  "every iteration below 15 Å, inside the focus mask.",
                  section="Masking", choices=[["static", "Static (as given)"], ["dynamic", "Dynamic (re-made inside it)"]]),
        "mask_tighten": F("Tighten the dynamic mask", MASK_TIGHTEN_HELP.replace("automatic (dynamic)", "dynamic")
                          + " Inside the focus mask.", section="Masking", choices=MASK_TIGHTEN_CHOICES),
        "local_reg": F("Local regularisation", "Weight each part of the region's references by its own SNR from each "
                                               "half alone (as Refine3D's).",
                       section="Reconstruction"),
        "local_reg_choose": F("Local regularisation strength", "Held-out: each half chooses the gain exponent (1, 4, 6 "
                                                               "or 9) under which a tenth of its own particles, left out "
                                                               "of its maps while it chooses, are most likely; kept once "
                                                               "that half chose the same twice, its particles then "
                                                               "back in (each half on its own). Fixed: the gain exponent below. Auto: held-out "
                                                               "while the gain exponent is -1, else that exponent.",
                              section="Reconstruction",
                              choices=[["auto", "Auto"], ["heldout", "Chosen by held-out particles"],
                                       ["fixed", "Fixed exponent"]]),
        "local_reg_power": F("Gain exponent", "The local regularisation's gain (2 s / (1 + 2 s)) to this power. -1: "
                                              "chosen by held-out particles (with strength Auto), or 1 with a fixed "
                                              "exponent. A value of 0 or more is used as it is.", section="Reconstruction"),
        "insertion": B("How particles go into the map",
                       "Best pose: each particle at its single best orientation (the default). Soft final iteration: "
                       "after the local refinement, one more iteration puts each particle in at all its likely "
                       "orientations, weighted by their probability. 4 best poses: weighted, in every iteration. A "
                       "value changed under the detailed settings (marginalisation, soft final iterations) wins.",
                       choices=[["best", "Best pose (default)"], ["final", "Best pose, then one soft final iteration"],
                                ["top4", "4 best poses, weighted"]]),
        "soft_final": F("Soft final iterations", "Iterations with soft insertion after the local refinement ends (each "
                                                 "particle at the local poses holding 99 % of its pose probability). "
                                                 "0: off.", section="Reconstruction"),
        "ref_denmod": F("Density-modified references (RefineX)", "Each half set aligns against its own half map of "
                                                                 "the region after density modification (in the focus "
                                                                 "mask), every iteration, as in 3D refinement: each "
                                                                 "half from its own data alone. The maps and their FSC "
                                                                 "still come from the images alone: judge by a model.",
                        section="Reconstruction"),
        "ref_denmod_from_a": F("Start below (Å)", "Density-modified references once the region's map is finer than "
                                                  "this.", section="Reconstruction"),
        "ref_denmod_strength": F("Strength", "1: the reference is the modified map; 0.5: halfway between the map and "
                                             "the modified map.", section="Reconstruction"),
        "marginalize": F("Pose marginalisation", "Insert each particle at its this many best local poses, weighted "
                                                 "by their probability. 0: best pose only.", section="Reconstruction"),
        "particle_scale": F("Per-particle contrast scale", "Fit a contrast scale for every particle (usually best "
                                                           "off).", section="Alignment"),
        "ewald": EWALD(S_RECON),
        "subpixel": F("Sub-pixel shifts", "Refine shifts between grid points, finer than half a pixel.",
                      section="Alignment"),
        "height_defocus": F("Defocus at the region's depth", "Move each particle's defocus by the height of the mask's "
                                                             "centre along the beam at its pose, as localized "
                                                             "reconstruction does. Symmetry copies then read their "
                                                             "image once per copy.", section="Alignment"),
        "height_sign": F("Height sign", "+1: defocus plus the height (right for a map of the right hand); -1: minus it, "
                                        "which fits better when the map has the other hand.", section="Alignment",
                         choices=[[1, "+1"], [-1, "-1"]]),
        "n_iter": F("Iterations", "Iterations of local search and reconstruction.", section="Alignment"),
        "res_start_a": F("Starting resolution (Å)", "Resolution of the first alignment (the initial low-pass of the "
                                                    "starting map). 0: the input map's resolution (at least 8 Å).",
                         section="Alignment"),
        "step_deg": F("Starting angular step (°)", "The first search step, halved once fewer than 30 % of particles "
                                                   "move; 0 = automatic from the starting resolution and the region's size.",
                      section="Alignment"),
        "min_step_deg": F("Finest angular step (°)", "Smallest angular step. auto: 0.3°. 3D refinement's rule for "
                                                     "going one step finer is not applied here: the limits and priors "
                                                     "of a focused refinement narrow the pose posterior. A number "
                                                     "fixes it.",
                          choices=[["auto", "auto (default)"], ["0.3", "0.3"]], free=True, section="Alignment"),
        "n_local": NLOCAL,
        **_view_fields("Alignment"),
        "drop_frac": DROP,
        "max_res_a": MAXRES,
        "diameter_a": F("Particle mask diameter (Å)", "Soft mask on the particle images. 0: from the particles (the "
                                                      "region's size for re-centred subtracted particles).",
                        section="Masking"),
        **SHARPEN,
        "save_iterations": SAVE_ITERS,
        "gpus": GPUS(),
    })

TYPES["CtfRefine"] = dict(
    name="CTF refinement (per-particle defocus)",
    blurb="Fits each particle's own defocus against its half map (gold standard), giving new particles with "
          "refined defocus.",
    needs="A finished 3D refinement (or local refinement, or one class of a 3D classification), or particles that "
          "come from one: an earlier CTF refinement, a polishing, or a selection of them.",
    typical="After a good high-resolution 3D refinement; then refine again on its particles.",
    inputs={"refine": I("Refinement or particles", "A 3D refinement (or local refinement, a class of a multi-model "
                        "refinement or 3D classification, ab initio): its particles, poses and half maps. Or an "
                        "earlier CTF refinement, a polishing or a selection of them: those images, at the poses and "
                        "half maps of the refinement behind them.")},
    fields={
        "range_a": B("Defocus search range (± Å)", "Defocus changes searched, from minus to plus this value."),
        "step_a": F("Search step (Å)", "Coarse search step; then a finer grid around the best value and a parabola "
                                       "fit.", section="Search"),
        "res_lo_a": F("Lowest resolution used (Å)", "Fit band starts at this resolution ...", section="Search"),
        "res_hi_a": F("Highest resolution used (Å)", "... and ends at this one. 0: the refinement's resolution.",
                      section="Search"),
        "plane": F("Per-micrograph plane", "Use a plane fitted to the particles' defocus on each micrograph instead "
                                           "of every particle's own value (less noisy for few particles per "
                                           "micrograph).", section="Search"),
        "shrink": F("Pull noisy offsets to the plane", "Measure how noisy each particle's offset is (from two halves "
                                                       "of its Fourier pixels) and pull it toward its micrograph's "
                                                       "plane by that much: offsets that are mostly noise go to the "
                                                       "plane, well-measured ones stay.", section="Search"),
        "fit_tilt": F("Fit beam tilt", "Fit the beam tilt (axial coma) per exposure group and correct it in the "
                                       "particle images.", section="Optics"),
        "fit_trefoil": F("Fit trefoil", "Fit trefoil (3-fold astigmatism) per exposure group and correct it in the "
                                        "particle images.", section="Optics"),
        "fit_mag": F("Fit anisotropic magnification", "Fit the magnification distortion of the images and correct "
                                                      "it (images resampled, defocus moved to the corrected frame).",
                     section="Optics"),
        "fit_spherical": F("Fit spherical aberration", "Fit the spherical aberration error. Even aberrations change "
                                                       "the CTF, not the image: applied in the CTF of the jobs "
                                                       "downstream when the optics are applied as the images are read, "
                                                       "reported only with corrected stacks.", section="Optics"),
        "fit_astig4": F("Fit 4th-order astigmatism", "Fit the 4th-order astigmatism (an even aberration: as Fit "
                                                     "spherical aberration).", section="Optics"),
        "fit_tetrafoil": F("Fit tetrafoil", "Fit tetrafoil (4-fold astigmatism; an even aberration: as Fit spherical "
                                            "aberration).", section="Optics"),
        "odd_zernike": F("Odd aberrations up to order", "Highest radial order of the odd aberrations (RELION's odd "
                                                        "Zernike maximum order): 3 = beam tilt and trefoil, 5 adds the "
                                                        "5th-order terms.", section="Optics", choices=[[3, "3"], [5, "5"]]),
        "even_zernike": F("Even aberrations up to order", "Highest radial order of the even aberrations (RELION's even "
                                                          "Zernike maximum order): 4 = spherical aberration, 4th-order "
                                                          "astigmatism and tetrafoil, 6 adds the 6th-order terms.",
                          section="Optics", choices=[[4, "4"], [6, "6"]]),
        "reset_tilt": F("Reset beam tilt", "Drop the beam tilt that earlier CTF refinements (or an import's RELION "
                                           "optics) applied to these particles, here and for every job downstream, "
                                           "before fitting.", section="Reset"),
        "reset_trefoil": F("Reset trefoil", "As Reset beam tilt, for trefoil.", section="Reset"),
        "reset_spherical": F("Reset spherical aberration", "As Reset beam tilt, for the spherical aberration error: "
                                                           "the nominal spherical aberration again.", section="Reset"),
        "reset_astig4": F("Reset 4th-order astigmatism", "As Reset beam tilt, for 4th-order astigmatism.",
                          section="Reset"),
        "reset_tetrafoil": F("Reset tetrafoil", "As Reset beam tilt, for tetrafoil.", section="Reset"),
        "reset_mag": F("Reset magnification", "As Reset beam tilt, for the anisotropic magnification: the images are "
                                              "no longer resampled for earlier fits.", section="Reset"),
        "optics_images": F("Apply the optics", "Corrected stacks: the images corrected for beam tilt and "
                                               "magnification are written into this job's own stacks (a copy of every "
                                               "particle). As the images are read: no copy - every job reading these "
                                               "particles corrects the images as it loads them and puts the even "
                                               "aberrations into the CTF.", section="Optics",
                           choices=(("stacks", "corrected stacks"), ("on_the_fly", "as the images are read"))),
        "optics_apply": F("When to apply the optics", "Held-out test: the optics are fitted on one half set's "
                                                     "particles and must improve the other half set's fit to its "
                                                     "own half map (and the other way round) by more than its "
                                                     "noise (Least held-out z) - a real aberration does, a fit to "
                                                     "noise does not. Least gain: applied when the fit on all "
                                                     "particles improves by Least gain to correct (an in-sample "
                                                     "rule). Otherwise the fit is only reported.",
                          section="Optics", choices=[["heldout", "Held-out test"], ["threshold", "Least gain"]]),
        "optics_min_z": F("Least held-out z", "Held-out test: the held-out improvement must be at least this many "
                                              "standard errors (counted over micrographs).", section="Optics"),
        "optics_heldout_test": F("Held-out test reading", "t: the held-out z is read as Student's t on (micrographs - 1) "
                                                         "degrees of freedom and must reach the probability Least "
                                                         "held-out z has under the normal distribution (calibrated "
                                                         "with few micrographs). Normal: the z against the normal "
                                                         "distribution.",
                                 section="Optics", choices=[["t", "t on micrographs - 1"], ["normal", "Normal"]]),
        "optics_min_gain_pct": F("Least gain to correct (%)", "With When to apply = Least gain: the optics are "
                                                              "applied (corrected stacks written, or applied as the "
                                                              "images are read) only when they improve the "
                                                              "particles' fit to the map by this many percent; "
                                                              "below that the fit is only reported.", section="Optics"),
        "exposure_groups": F("Exposure groups", "Groups fitted for their own beam tilt: 0 = from the movies' beam / "
                                                "image shifts (EPU .xml, SerialEM .mdoc; one group without them), N = "
                                                "N groups by clustering those shifts.", section="Optics"),
        "groups_from": F("Exposure groups from", "Automatic: the particles' own optics groups (an imported set with "
                                                 "several), else the beam-tilt groups of the Import movies job, else "
                                                 "EPU's file names (FoilHole_..._Data_a_b: one group per b), else "
                                                 "the movies' beam shifts (also when Exposure groups is above 0).",
                         section="Optics", choices=[["auto", "Automatic"], ["particles", "The particles' optics groups"],
                                                    ["import", "The Import movies job's groups"],
                                                    ["epu_name", "EPU file names"],
                                                    ["beam_shift", "The movies' beam shifts"], ["one", "One group"]]),
        "given_tilt": F("Beam tilt given with the groups", "When the groups come with a beam tilt RELION fitted: start "
                                                           "the fit from it, apply it as it is (not fitted again), or "
                                                           "ignore it.", section="Optics",
                        choices=[["start", "Start the fit from it"], ["apply", "Apply it as given"],
                                 ["ignore", "Ignore it"]]),
        "optics_particles": F("Particles for the optics fit", "Random particles used to fit beam tilt, aberrations "
                                                             "and magnification.", section="Optics"),
        "batch": F("Batch size", "Particles per GPU batch (reduced automatically if memory is short).",
                   section="Performance"),
        "gpus": GPUS(),
        "cls": B("Class", "When the refinement has classes (Multi-model refinement, 3D classification, Ab initio with "
                          "several models): the class whose particles and half maps are used. Opening the job's card "
                          "and clicking a class sets it. Only that class's particles are passed on (on symmetry "
                          "copies: the particles whose best-fitting copy is in the class, each once)."),
        "ewald_check": F("Check the Ewald sphere sign", "After the fits, reconstruct the particles at their poses with "
                                                        "the refined defocus three times - flat and with the Ewald "
                                                        "sphere correction of either sign - and compare their FSC: "
                                                        "which sign suits these maps (it follows the map's hand) and "
                                                        "whether it gains anything. A 3D refinement or Reconstruct "
                                                        "with Ewald sphere correction 'From the CTF refinement' uses "
                                                        "the sign found here.", section="Search"),
        "ewald": F("Fit on the Ewald sphere", "The image model the defocus and optics fits score against: flat (the "
                                              "projection approximation), or the curved Ewald sphere with either sign "
                                              "(each frequency's two side bands, as the Ewald sphere correction of a "
                                              "3D refinement). Automatic: the sign the refinement behind the poses "
                                              "reconstructed with, else the one a CTF refinement behind these "
                                              "particles found, else this job's own check made before the fits; flat "
                                              "when none is measured.", section="Search",
                   choices=[["off", "Flat"], ["+1", "+1"], ["-1", "-1"], ["auto", "Automatic"]], accepts=EWALD_WORDS),
        "astigmatism": F("Refine astigmatism", "After the per-particle defocus: a change of the astigmatism per "
                                               "micrograph, or per particle about its micrograph's (pulled toward it by "
                                               "how well each is measured). Applied only when it is real: fitted on "
                                               "one half set's particles of each micrograph, it must improve the fit "
                                               "of the other half set's (z at least the optics test's threshold); per "
                                               "particle, a second test on two halves of the Fourier pixels. Written "
                                               "into the particles' defocus U, V and angle.", section="Local CTF",
                         choices=[["off", "Off"], ["micrograph", "Per micrograph"], ["particle", "Per particle"]]),
        "phase_shift": F("Refine phase shift", "As Refine astigmatism, for the phase shift of a phase plate; written "
                                               "into the particles' phase shift.", section="Local CTF",
                         choices=[["off", "Off"], ["micrograph", "Per micrograph"], ["particle", "Per particle"]]),
        "bfactor": F("Refine B-factor and scale", "A B-factor and a scale per micrograph (relative to the median "
                                                  "micrograph), each applied when it passes its held-out test; every "
                                                  "later job's CTF weights the micrographs by them, and RELION / "
                                                  "cryoSPARC exports carry them.", section="Local CTF",
                     choices=[["off", "Off"], ["micrograph", "Per micrograph"]]),
        "image_window": F("Images read in", "The window the fits read the images in: the whole box (as the 3D jobs "
                                            "reconstruct from) or the particle mask, which cuts the high-resolution "
                                            "signal the CTF moves out of the particle - more at higher defocus, which "
                                            "a B-factor per micrograph would then follow. Automatic: the whole box "
                                            "when a local term is on.", section="Local CTF",
                          choices=[["auto", "Automatic"], ["box", "Whole box"], ["particle", "Particle mask"]]),
    })

TYPES["Polish"] = dict(
    name="Particle polishing",
    blurb="Tracks each particle's motion through the movie frames against the refined map and re-sums the frames "
          "with per-frame weights, giving sharper particles.",
    needs="A finished 3D refinement of whole particles (or local refinement, or a class), best at 4.5 Å or finer: a "
          "coarser one gets a warning.",
    typical="Late: after 3D refinement and CTF refinement, then refine again on the polished particles.",
    inputs={"refine": P_REFINE},
    fields={
        "min_resolution_a": F("Required map resolution (Å)", "Refuse the job unless the refinement reaches this "
                                                            "resolution (Å); 0 (default): no check.",
                               section="Requirements"),
        "max_res_a": F("Highest resolution used (Å)", "Finest resolution used for tracks and weights. 0: the "
                                                     "refinement's resolution.", section="Tracks"),
        "sigma_c0_a": F("Prior: position offset (Å)", "How far a particle's mean position is expected to be from its "
                                                      "refined centre.", section="Tracks"),
        "sigma_c1_a": F("Prior: drift (Å)", "Expected straight-line drift of a particle over the whole movie.",
                        section="Tracks"),
        "sigma_c2_a": F("Prior: curvature (Å)", "Expected curvature of a particle's track.", section="Tracks"),
        "stats_movies": F("Movies for frame weights", "Number of random movies used to fit the per-frame weights.",
                          section="Frame weights"),
        "refocus_box_a": F("Compact refocused box (Å, experimental)",
                           "Experimental: polishing works in its usual box, multiplies each polished particle by its "
                           "own CTF there (its per-particle values, e.g. a CTF refinement's) and stores only a box of "
                           "this size, so a compact box holds the signal the CTF "
                           "spreads around the particle. 0: off - or, when the particles were extracted with CTF "
                           "refocusing, the same window and box as that extraction. -1: off even then - the whole window "
                           "(box size, else the refocused input's window) is written with the plain CTF, so a CTF "
                           "refinement can take the polished particles. About 1.2-1.3 times the particle "
                           "size, smaller than the box polishing works in.", section="Output"),
        "box_a": F("Box size (Å)", "Box edge of the polished particles. 0: the extraction's. Polishing cuts the "
                                   "particles from the movies again, so a box too small for the high-resolution "
                                   "signal the CTF spreads around the particle can be widened here.",
                   section="Output"),
        "box_px": F("Box after Fourier cropping (px)",
                    "The polished particles' box in pixels: the box above (in Å) is cut from the movies at the "
                    "micrographs' pixel size and Fourier-cropped to this many pixels, so the pixel size is the box in "
                    "Å divided by it (480 Å at 320 px: 1.5 Å/px), as Extract's box after Fourier cropping. Even. 0: the "
                    "extraction's pixel size. Smaller stacks, but the Nyquist frequency (twice the pixel size) limits "
                    "the resolution: the job warns when it is within 1.2 times the refinement's. The tracks are still "
                    "fitted to the refinement's resolution (max_res_a), so the GPU memory falls only when the box is "
                    "wider than that band needs.",
                    section="Output"),
        "warp": F("Frame warp", "Fits one smooth displacement field per micrograph, per half set, to the particles against "
                                "their own half map, on top of the patch motion. Each particle's track is then a small "
                                "residual about it, so weak particles borrow from their neighbours.", section="Frame warp"),
        "warp_max_grid": F("Largest grid", "Largest spatial grid tried (n x n nodes over the micrograph). Particles left "
                                           "out of the fit decide which grid is kept; none, if no grid gains. 0: no field, "
                                           "tracks only.", section="Frame warp"),
        "warp_knots": F("Time knots", "Largest number of time knots tried over the movie.", section="Frame warp"),
        "warp_sigma_a": F("Prior: spread over the micrograph (Å)", "How much the field is expected to differ across the "
                                                                   "micrograph, per node.", section="Frame warp"),
        "warp_per_half": F("One field per half set", "Each half set's field comes only from its own particles, so nothing "
                                                     "fitted on one half moves the particles of the other. Off: one "
                                                     "field from all particles.", section="Frame warp"),
        "warp_folds": F("Folds", "Folds of left-out particles deciding the grid.", section="Frame warp"),
        "warp_min_gain": F("Smallest gain (nats)", "A finer grid is kept when the left-out particles gain more than this.",
                           section="Frame warp"),
        "warp_track_scale": F("Track prior scale", "The tracks' priors about the field: this times the three priors above. "
                                                   "0: no per-particle track, the field alone.", section="Frame warp"),
        "warp_range_a": F("Largest displacement (Å)", "Largest displacement of a particle from its motion-corrected place "
                                                      "that the fit can reach.", section="Frame warp"),
        "joint_rounds": F("Joint fit rounds (prototype)", "Pose, track, defocus and field fitted together per micrograph, this "
                                                          "many rounds. 0: off. Needs the frame warp.", section="Frame warp"),
        "joint_sigma_rot_deg": F("Joint fit: pose prior (°)", "How far the joint fit expects a particle's pose to move.",
                                 section="Frame warp"),
        "joint_sigma_df_a": F("Joint fit: defocus prior (Å)", "How far the joint fit expects a particle's defocus to move.",
                              section="Frame warp"),
        "defocus_frames": F("Per-frame defocus", "Fits how each particle's defocus changes over the movie (the ice "
                                                 "moving along the beam and tilting during the exposure), per half set, "
                                                 "and corrects each frame's CTF to the particle's own defocus before the "
                                                 "frames are summed. Plane: one surface over the micrograph whose "
                                                 "height, tilt and curvature change smoothly over the movie. Particle: "
                                                 "also each particle's own change. Only the change over the movie is "
                                                 "fitted; the particle's mean defocus stays. A surface is kept only "
                                                 "where particles left out of its fit gain. Always per half set. Needs "
                                                 "the frame warp or Bayesian motion.",
                            section="Per-frame defocus", choices=(("off", "off"), ("plane", "surface per micrograph"),
                                                                  ("particle", "surface + each particle"))),
        "defocus_frames_degree": F("Largest surface", "0: the micrograph moves along the beam as a whole; 1: a plane "
                                                      "(its tilt changes too); 2: a curved dome. Each is kept only when "
                                                      "left-out particles gain.", section="Per-frame defocus"),
        "defocus_frames_knots": F("Time knots", "Largest number of time knots over the movie (2: a change linear in "
                                                "time).", section="Per-frame defocus"),
        "defocus_frames_sigma_a": F("Prior: surface (Å)", "How large the surface's defocus change is expected to be, "
                                                          "per coefficient and knot.", section="Per-frame defocus"),
        "defocus_frames_sigma_particle_a": F("Prior: each particle (Å)", "How large a particle's own change over the "
                                                                         "movie is expected to be (Particle only).",
                                             section="Per-frame defocus"),
        "defocus_frames_range_a": F("Largest change (Å)", "Largest per-frame defocus change the fit can reach.",
                                    section="Per-frame defocus"),
        "defocus_frames_min_gain": F("Smallest gain per parameter (nats)", "A finer surface is kept when the left-out "
                                                                           "particles gain more than this per "
                                                                           "parameter it adds.",
                                     section="Per-frame defocus"),
        # (bayesian gained little on the beta-gal tutorial movies, EMPIAR-10204: map-model FSC 0.723 vs 0.721)
        "motion": F("Motion model", "Tracks: each particle on its own, a smooth track (offset, drift, curvature). "
                                    "Bayesian: RELION's Bayesian polishing model - a position in every frame, "
                                    "neighbours moving alike (a Gaussian-process prior over the particles of each half "
                                    "set of a micrograph) and smooth over the frames; its three priors are fitted on a "
                                    "subset of movies by cross-validation. Tracks are the default: bayesian takes "
                                    "about twice the time.",
                    section="Motion", choices=(("tracks", "smooth track per particle"),
                                               ("bayesian", "Bayesian (neighbours coupled)"))),
        "bayes_sigma_vel": F("Velocity prior (Å per e/Å²)", "How fast particles are expected to move per unit of dose "
                                                         "(RELION's s_vel). With the fit on: where the search starts.",
                             section="Motion"),
        "bayes_sigma_div": F("Correlation distance (Å)", "Distance over which neighbours' motion stops being alike "
                                                         "(RELION's s_div). Large: the micrograph moves as one; small: "
                                                         "every particle on its own.", section="Motion"),
        "bayes_sigma_acc": F("Acceleration prior (Å per e/Å²)", "How much a particle's velocity may change from frame to "
                                                                "frame (RELION's s_acc). 0: no acceleration prior.",
                             section="Motion"),
        "bayes_fit": F("Fit the motion priors", "Fit the three priors on a subset of movies: trajectories fitted on the "
                                                "low resolutions against each particle's own half map are scored on the "
                                                "high resolutions against the other half map; kept only when it also "
                                                "predicts left-out frames better. Off: the values above.",
                       section="Motion"),
        "bayes_particles": F("Particles for the prior fit", "About this many particles (whole movies) are used to fit "
                                                            "the priors.", section="Motion"),
        "bayes_fit_fraction": F("Fit band share", "Share of the motion's information (low resolutions) the prior fit's "
                                                  "trajectories see; the resolutions above score them.", section="Motion"),
        "bayes_refit_weights": F("Frame weights after the motion", "Measure the per-frame weights again on the prior "
                                                                   "fit's movies with the frames moved along their "
                                                                   "trajectories.", section="Motion"),
        "cache_gb": F("Memory for frame cuts (GB)", "Host memory that keeps the particles' frame cuts from the first "
                                                   "pass for the second, so those movies are not decoded twice. -1: a "
                                                   "third of the free memory, 0 (default): none - reading the movies "
                                                   "again is faster.", section="Performance"),
        "seed": F("Random seed", "Seed for choosing the movies used for the frame weights.", section="Other"),
        "dtype": MRC_PRECISION("the polished particle stacks"),
        "particle_format": PARTICLE_FORMAT("the polished particle stacks"),
        "batch": F("Batch size", "Particles per GPU batch.", section="Performance"),
        "gpus": GPUS_SHARED(),
        "cls": B("Class", "When the refinement has classes (Multi-model refinement, 3D classification, Ab initio with "
                          "several models): the class whose particles and half maps are used. Opening the job's card "
                          "and clicking a class sets it. Only that class's particles are polished and passed on."),
    })

TYPES["RefineChain"] = dict(
    name="Refinement rounds (CTF, polishing, refinement)",
    blurb="Runs CTF refinement, polishing and 3D refinement round after round and stops when the mean FSC over a fixed "
          "band, in the starting mask, stops rising. Every stage is an ordinary job you can open.",
    needs="A finished high-resolution 3D refinement with movies behind it.",
    typical="Last, in place of queueing CTF refinement, polishing and refinement by hand.",
    inputs={"refine": P_REFINE},
    fields={
        "gpus": GPUS(),
        "rounds": F("Largest number of rounds", "Rounds of CTF refinement, polishing and refinement.", section="Rounds"),
        "ctf": F("CTF refinement", "Run the CTF refinement stage of each round.", section="Rounds"),
        "polish": F("Polishing", "Run the polishing stage of each round.", section="Rounds"),
        "warp": F("Frame warp", "Polish with a smooth displacement field per micrograph.", section="Rounds"),
        "particle_format": PARTICLE_FORMAT("each round's polished particles", dtype=False, section="Rounds",
                                           extra="Compact int8 + zstd falls back to int8 when no zstd library is "
                                                 "installed."),
        "stop_gain": F("Stop below this gain", "Stop when the mean FSC over the band rises by less than this in a round.",
                       section="Stopping"),
        "band_lo_a": F("Band: from (Å)", "The band of that mean starts here. 0: 1.35 x the starting resolution.",
                       section="Stopping"),
        "band_hi_a": F("Band: to (Å)", "... and ends here. 0: the starting resolution.", section="Stopping"),
        "attribute": F("Gains by step", "At the end, take the chain from the start to the best round apart at fixed "
                                        "poses (a Gains by step job): each CTF refinement, polishing and realignment's "
                                        "own gain in this band and the starting mask, with its noise.",
                       section="Stopping"),
        "model": F("Model for the gains (PDB id or file)", "An atomic model for the gains' map-model FSC. Empty: half "
                                                           "maps only.", section="Stopping"),
        "ctf_options": F("CTF refinement settings", "name=value,name=value for the CTF refinement jobs.", section="Stages"),
        "polish_options": F("Polishing settings", "name=value,name=value for the Polish jobs.", section="Stages"),
        "refine_options": F("Refinement settings", "name=value,name=value for the refinement jobs, over the starting "
                                                   "refinement's own settings (helical ones too, continued from its map "
                                                   "and poses).", section="Stages"),
        "sym": F("Symmetry", "Point group of the rounds' maps. Empty: the start's (a helical start stays C1).",
                 section="Stages"),
        "ewald": F("Ewald sphere correction", "Corrects the curvature of the Ewald sphere in the rounds' refinements "
                                              "and in the reconstruction polishing fits against (Russo & Henderson "
                                              "2018; RELION's --ewald). Matters for thick particles at high resolution. "
                                              "As the start: its own setting. From the CTF refinement: the sign each "
                                              "round's CTF refinement measured (its Ewald check), else off; with CTF "
                                              "refinement on, the sign is measured again every round. Both: tries +1 "
                                              "and -1 and keeps the better. The wrong sign is worse than none.",
                   section="Stages",
                   choices=[["start", "As the start"], ["off", "Off"], ["+1", "+1"], ["-1", "-1"],
                            ["both", "Both: keep the better sign"], ["auto", "From the CTF refinement"]],
                   accepts=EWALD_WORDS + EWALD_BOTH),
    })

TYPES["AttributeGains"] = dict(
    name="Gains by step (CTF, polishing, realignment)",
    blurb="Takes a chain of CTF refinement, polishing and 3D refinement apart at fixed poses: every step's images and "
          "poses reconstructed the same way, in one mask and fixed bands, so each step's gain is measured on its own, "
          "with its noise from leaving out groups of micrographs.",
    needs="A finished 3D refinement with CTF refinement or polishing (or another refinement) behind it on the same "
          "particles, with half sets.",
    typical="After CTF refinement, polishing and refinement (by hand or with Refinement rounds), to see which step "
            "improved the map and whether a step only added noise.",
    inputs={"refine": I("Last refinement", "The refinement the chain ends with."),
            "start": I("Start from", "The refinement to start from. Empty: the last refinement before the first CTF "
                                     "refinement or polishing behind the last one."),
            "model_job": I("Atomic model", "A fitted or refined model for the map-model FSC (or the model setting). "
                                           "Empty: half maps only.")},
    fields={
        "order": B("Order of the steps", "Corrections first: every CTF refinement and polishing at the starting poses, "
                                         "then the realignment to the final poses. As run: each correction at the poses "
                                         "it was fitted at, each refinement where it happened. Steps interact, so the "
                                         "order changes how the total is split.",
                   choices=[["corrections_first", "Corrections first"], ["as_run", "As run"]]),
        "mask": B("Mask", "The one mask of every FSC. Start: the starting refinement's mask. Or a Create mask job number / "
                          ".mrc path; None: the soft particle sphere.",
                  choices=[["start", "The start's mask"], ["none", "None (soft sphere only)"]], free=True,
                  job_types=MASK_JOBS),
        "model": B("Model (PDB id or file)", "An atomic model for the map-model FSC, placed once on the first state's map "
                                             "(both hands tried). Empty: the Atomic model input, or none."),
        "band_lo_a": F("Band: from (Å)", "The top band of the mean FSC starts here. 0: 1.25 x the finest crossing.",
                       section="Bands"),
        "band_hi_a": F("Band: to (Å)", "... and ends here. 0: the finest interpolated 0.143 crossing of the states and "
                                       "the refinements' own maps. The middle band runs from 2 x this value to the top "
                                       "band.", section="Bands"),
        "groups": F("Noise: micrograph groups", "Every state's maps are made again without each group of micrographs; "
                                                "the spread of those maps gives each step's standard error.",
                    section="Noise"),
        "draws": F("Noise: phase randomisations", "Seed sets of the corrected FSC's phase randomisation each gain is "
                                                  "averaged over.", section="Noise"),
        "z_noise": F("Within noise below (SE)", "A gain smaller than this many standard errors is reported as within "
                                                "noise.", section="Noise"),
        "seed": F("Random seed", "The micrographs' assignment to groups.", section="Noise"),
        "max_res_a": F("Resolution limit (Å)", "Images and maps only to this resolution (Nyquist there). 0: 0.85 x the "
                                               "finest resolution reported by the chain's refinements.",
                       section="Reconstruction"),
        "pad": F("Padding", "Padding of the 3D spectra, the same for every state: 0 automatic (2 when it fits the GPU), "
                            "1 or 2.", section="Reconstruction", choices=[[0, "automatic"], [1, "1"], [2, "2"]]),
        "particle_scale": F("Per-particle scale", "Use the per-particle contrast scales each state's poses carry.",
                            section="Reconstruction"),
        "sym": F("Symmetry", "The point group of every state's map. Empty: the last refinement's. It is never applied unless the user states it.",
                 section="Reconstruction", choices=[["", "as the last refinement"]] + SYM_CHOICES, free=True),
        "save_maps": F("Write the states' half maps", "Also write every state's two half maps (data/NNN/states/).",
                       section="Reconstruction"),
        "diameter_a": DIAM_3D,
        "gpus": GPUS(multi=False),
    })

TYPES["Modes3D"] = dict(
    name="Modes3D (modes of variation)",
    blurb="Finds the main ways the density varies between particles at fixed poses (the covariance of the "
          "density estimated from the particles; Katsevich et al. 2015, Andén & Singer 2018) and each particle's "
          "position along them.",
    needs="Particles and a consensus 3D refinement.",
    typical="After a consensus refinement, to see flexibility; then Variability maps & clusters.",
    inputs={"particles": I("Particles", "The particles (a Symmetry expansion: every copy, each image read once; "
                                        "subtomograms: a tomography refinement or a Select of one, every tilt image "
                                        "of a particle with its own pose and CTF)."),
            "poses": I("Poses", "The poses, shifts and half sets: a consensus refinement, or a Local refinement - "
                                "its region, in its frame, with its subtraction."),
            "mask": I("Mask", "Region the modes may use. Empty: the poses job's mask (a Local refinement's focus "
                              "mask, a refinement's solvent mask). A Create mask job "
                              "with From local resolution: Whole particle keeps the weak, poorly resolved parts a "
                              "single threshold drops - often where the motion is.")},
    fields={
        "n_modes": B("Number of modes", "How many modes of variation are solved (together)."),
        "filter_res_a": B("Resolution of the modes (Å)", "Finest resolution of the modes; the particles are loaded "
                                                         "only to this resolution."),
        "sym": SYM("Symmetry imposed on the mean and the modes. C1 allows motions that break the consensus symmetry."),
        "classes": B("Use only classes", "When the poses come from a 3D classification or Multi-model refinement: "
                                         "only the particles of these classes (1-based numbers; choosing a class card "
                                         "as the particles fills it). Empty: all."),
        "highpass_a": F("High-pass (Å)", "Leave out frequencies coarser than this, e.g. 50 when ice or normalisation "
                                         "gradients take the first mode. 0: none.", section="Modes"),
        "method": F("Method", "The covariance of the density fitted to the particles' second moments (its "
                              "eigenvectors are the modes; coordinates from one least-squares solve).", section="Modes",
                    choices=[["covariance", "Covariance fit"]]),
        "n_iter": F("Iterations", "Least-squares steps of the covariance fit (0: 12).", section="Modes"),
        "reg_lambda": F("Regularisation", "Not used by the covariance fit.", section="Modes"),
        "per_particle_scale": F("Per-particle contrast scale", "Fit a contrast scale per particle, so ice thickness "
                                                               "and normalisation differences do not become a mode.",
                                section="Modes"),
        "half_check": F("Check modes on half sets", "Also solve each half set on its own and report how well each "
                                                    "mode reproduces (noise does not). Takes twice the time.",
                        section="Validation"),
        "max_particles": F("Particles used", "A random subset of this many particles. 0: all.", section="Modes"),
        "n_frames": F("Frames per mode", "Frames of each mode's volume series (open the .cxc in ChimeraX).",
                      section="Output"),
        "series_range": F("Series range (SD)", "The series runs from minus to plus this many standard deviations "
                                               "along the mode.", section="Output"),
        "diameter_a": F("Particle diameter (Å)", "For the mean map's sphere mask. 0: from the extraction.",
                        section="Masking"),
        "tilt_images": F("Tilt images per particle (tomography)", "For subtomogram particles (a tomography "
                                                                  "refinement as the particles): every tilt image of "
                                                                  "a particle shares its one coordinate. 0 = all its "
                                                                  "tilt images; n = the n nearest 0° (1: the particles "
                                                                  "as single images, for comparison). Not used on "
                                                                  "single-particle images.", section="Modes"),
        "seed": SEED,
        "gpus": GPUS(),
    })

TYPES["ModeMaps"] = dict(
    name="Variability maps & clusters",
    blurb="Turns a Modes3D job into maps: a movie along each mode, reconstructions in bins along a mode, or "
          "clusters of particles as 3D classes.",
    needs="A Modes3D job.",
    typical="After Modes3D; clusters can be selected and refined like 3D classes.",
    inputs={"modes3d": I("Modes3D job", "The Modes3D (modes) job.")},
    fields={
        "kind": B("Output", "Series: a volume series along each mode (no particles read). Bins: reconstructions of "
                            "equal-size particle bins along one mode. Clusters: groups of particles found in the mode "
                            "coordinates, one map per cluster. Path: a volume series through the points of a path "
                            "drawn in the volume explorer (the Modes3D page). Kernel maps: one map for each chosen "
                            "particle, the particle left out of every fit.",
                  choices=[["clusters", "Clusters (3D classes)"], ["bins", "Bins along a mode"],
                           ["series", "Volume series"], ["path", "Series along a path"],
                           ["kernel", "Maps of chosen particles (kernel maps)"]]),
        "kernel_uids": B("Kernel target UIDs", "Kernel maps: the particles to reconstruct, as comma-separated UIDs "
                         "(the uid column of the Modes3D job's particle table, read with the Python API or MCP). "
                         "Each is left out of every fit and gets its own map. Leave Modes used empty. Disk: up to "
                         "six maps of the output box per target (the chosen map; the local candidate's map, "
                         "unmasked map, mask and two half maps), about 650 MB per target at 300 pixels.",
                         section="Reconstruction"),
        # Ranked, measured on chosen particles of CryoBench (mean masked FSC-AUC to the true state, 100 particles per
        # data set). With the defaults (the Modes3D rank 3, rank_cap 32, maps on the 128-pixel image grid): IgG-1D
        # 0.358 from a Modes3D job at 8 A, Tomotwin-100 0.191 at 14.4 A, the rank-3 linear map 0.312 and 0.080. A
        # confirmation run with rank caps 10 to 32 and 96-pixel fits: four data sets 0.318, the rank-10 linear map
        # 0.252. Clusters, lasso selections and paths keep their own maps until ranked maps are measured for them.
        "kernel_method": F("Kernel estimator", "Ranked (default): the linear map at the rank that held-out images "
                           "support, the neighbourhood's residual detail (shrunk by the agreement of the two halves) "
                           "or a direct local map, whichever predicts held-out neighbouring images best; a direct "
                           "local map only where it also beats a zero prediction in every held-out group. At rank "
                           "zero every target gets one shared mean map. Clusters, lasso selections and paths keep "
                           "their own maps (Clusters, the volume explorer's selection, Path). Legacy (experimental): "
                           "one local kernel map per target from its nearest particles in each half, the width "
                           "chosen by held-out images.",
                           section="Reconstruction", choices=[["ranked", "Rank-aware complete maps"],
                           ["legacy", "Legacy kernel maps (experimental)"]]),
        # rank_cap 32 (default): on CryoBench the chosen maps reached a mean FSC-AUC of 0.358 (IgG-1D) and 0.191
        # (Tomotwin-100), with 16 0.355 and 0.159, with 0 (the Modes3D rank alone, 3) 0.350 and 0.097; the fits took
        # about seven times as long as at 0 and up to 11 GB of GPU memory for 80,000 images.
        "rank_cap": F("Additional kernel fit rank", "Kernel maps: the rank of a second covariance fit beside the "
                      "Modes3D rank; held-out images choose the rank among both fits' prefixes. A higher rank can "
                      "follow more of the particles' variation and takes longer and more GPU memory. 0: no second "
                      "fit. Otherwise at least the Modes3D rank.",
                      section="Reconstruction"),
        "modes": B("Modes used", "1-based mode numbers (e.g. \"1, 2\"); empty: all. Bins use the "
                                 "first one listed. A path moves along every mode its points give (leave empty)."),
        "n_clusters": B("Number of clusters", "Clusters: number of groups."),
        # deconvolve off (default; opt-in): on 80,509 particles of a five-state real case (8 modes) the clusters' ARI
        # against the published labels 0.735 vs 0.631-0.650 for the mixture of the posterior means, on a held-out
        # three-state synthetic set 0.732 vs 0.660; on held-out two-state sets with realistic noise equal within 0.006
        # or worse (20 % partner occupancy 0.200 -> -0.031, mixture seeds agreeing 0.62 -> 0.09;
        # docs/covariance-modes.md).
        "deconvolve": F("Noise-aware clusters", "Clusters: each particle's coordinates enter the mixture with their "
                        "own uncertainty, so poorly measured particles neither widen a cluster nor form one of their "
                        "own. Off: a mixture of the coordinates as they are.", section="Clusters"),
        "n_bins": B("Number of bins", "Bins: number of bins along the mode (equal numbers of particles)."),
        "n_frames": F("Frames per mode", "Series: frames per mode. Path: frames along the path.", section="Series"),
        "path": F("Path", "Path: the points it passes through, in mode coordinates (standard deviations), one point "
                          "per mode list: \"z1 z2 z3; z1 z2 z3\". The volume explorer fills it.", section="Series"),
        "series_range": F("Series range (SD)", "Series: from minus to plus this many standard deviations along the "
                                               "mode.", section="Series"),
        "max_res_a": F("Highest resolution loaded (Å)", "Reconstructions: finest resolution loaded. 0: Nyquist for "
                                                       "clusters and kernel maps, the modes' resolution for bins.",
                       section="Reconstruction"),
        "sym": SYM("Reconstructions: symmetry. Empty: the Modes3D job's.", level="advanced",
                   section="Reconstruction"),
        "seed": SEED,
        "gpus": GPUS(),
    })


TYPES["MaskCreate"] = dict(
    name="Create mask",
    blurb="Makes a soft mask from a map: automatically, or with your own threshold, kept segments and added / "
          "removed regions.",
    needs="A job with a 3D map (refinement, classes, sharpened, density-modified or imported map).",
    typical="For focused classification, local refinement, signal subtraction or sharpening with a custom mask.",
    inputs={"map": I("Map from", "The job whose map is masked (its half maps, where it has them, set the automatic "
                                 "threshold)."),
            "variability": I("Variability from", "Optional: a Modes3D job. A most-solid or most-variable mask is then "
                                                 "made from the variance its reproducible modes give each voxel "
                                                 "instead of the local resolution.")},
    fields={
        "cls": B("Class", "For a job with several maps (Multi-model refinement, 3D classification, variability "
                          "clusters): the class (1-based) whose map is masked."),
        "local_res_mask": B("From local resolution", "Off: the usual mask. Most solid part: the best-resolved share "
                            "of the usual mask (a rigid core for local refinement). Most variable part: the "
                            "worst-resolved share - local resolution is a proxy: poor resolution means flexibility OR "
                            "partial occupancy (or a detergent micelle), it cannot tell which. Whole particle: each "
                            "region low-passed to its own local resolution before the threshold, so weak, poorly "
                            "resolved density is kept (a mask for Modes3D). The local-resolution map is the map's "
                            "own (a refinement with local resolution on, a Sharpen job of it), else measured here "
                            "from the half maps.",
                            choices=[["off", "Off"], ["core", "Most solid part"], ["variable", "Most variable part"],
                                     ["whole", "Whole particle, weak parts kept"]]),
        "local_res_percent": F("Share kept (%)", "Most solid / most variable part: the share of the usual mask's "
                                                 "volume kept. 0: 50 % for the solid part, 30 % for the variable part.",
                               section="Local resolution"),
        "local_res_cut": F("Cut (Å)", "Most solid / most variable part: the local resolution that divides them "
                                      "instead of a share (solid: this or better; variable: this or worse). With a "
                                      "Modes3D input: a variance. 0: from the share.", section="Local resolution"),
        "local_res_min_a3": F("Smallest piece (Å³)", "Pieces of the chosen part smaller than this are dropped.",
                              section="Local resolution"),
        "local_res_map": F("Local-resolution map", "Empty: the map's own (or a Sharpen job's of it), else measured "
                                                   "from its half maps. Or a job number / .mrc path.",
                           section="Local resolution", free=True, job_types=("Sharpen", "Refine3D", "LocalRefine",
                                                                             "HeteroRefine", "Class3D", "MaskCreate")),
        "threshold": B("Threshold", "Density threshold on the low-passed map (map units). 0: automatic, from the "
                                    "noise level."),
        "extend_a": B("Extend (Å)", "The thresholded density is grown by this much ..."),
        "soft_a": B("Soft edge (Å)", "... then given a soft (cosine) edge this wide."),
        "invert": B("Invert", "The mask of everything else, e.g. to subtract a region."),
        "lowpass_a": F("Low-pass (Å)", "Low-pass filter before thresholding. 0: 1.5 × the map's resolution, at "
                                       "least 8 Å, capped at a quarter of the box width (the cap is never "
                                       "below 15 Å).", section="Threshold"),
        "sigma_level": F("Automatic threshold (noise SD)", "Automatic threshold in noise standard deviations (from "
                                                           "the half-map difference).", section="Threshold"),
        "keep_frac": F("Drop small pieces (fraction)", "Connected pieces smaller than this fraction of the largest "
                                                       "are dropped.", section="Threshold"),
        "max_pieces": F("Keep the largest pieces", "Keep only this many of the largest connected pieces. 0: every "
                                                   "piece the fraction above keeps.", section="Threshold"),
        "fill_holes": F("Fill holes", "Close cavities inside the density that the solvent cannot reach (a channel's "
                                      "pore, a cage's lumen).", section="Threshold"),
        "within": F("Keep within regions", "The mask limited to these regions: \"sphere x y z r\", \"box x0 y0 z0 x1 "
                                           "y1 z1\" or \"cylinder x y r z0 z1\" (along z), Å from the box corner; "
                                           "separate several with \";\".", section="Regions"),
        "n_segments": F("Number of segments", "The density is split into this many segments around its strongest "
                                              "peaks (numbered in the figure).", section="Regions"),
        "segments": F("Keep segments", "Keep only these segments (numbers from the figure, e.g. \"2, 5\"). Empty: "
                                       "all.", section="Regions"),
        "include": F("Always include regions", "Regions always in the mask: \"sphere x y z r\" or \"box x0 y0 z0 x1 "
                                               "y1 z1\" in Å from the box corner; separate several with \";\".",
                     section="Regions"),
        "exclude": F("Exclude regions", "Regions taken out, in the same form (e.g. a detergent belt, a flexible "
                                        "domain).", section="Regions"),
        "markers": F("Markers", "Points on the map, easiest clicked in the mask editor: \"remove domain x y z r\" takes "
                                "out the whole domain at that point, divided from the rest at its neck (e.g. a Fab); "
                                "\"keep domain x y z r\" holds a domain in (alone: only the marked domains stay); "
                                "\"remove sphere x y z r\" / \"keep sphere x y z r\" act on that ball only. Å from "
                                "the map's corner; separate several with \";\".", section="Regions"),
        "strokes": F("Brush strokes", "Painted in the mask editor, in order: \"remove x y z r x y z r ...\" clears the "
                                      "balls along the stroke, \"keep x y z r ...\" brings back the density above the "
                                      "threshold there. Å from the map's corner; separate several with \";\".",
                     section="Regions"),
        "erase": F("Erased density", "Spheres of the map erased before the mask is made, easiest placed in the mask "
                                     "editor (Erase density): \"inside x y z r\" sets the low-passed map to 0 inside "
                                     "the sphere, \"outside x y z r\" everywhere outside it, so the threshold, pieces "
                                     "and soft edge then work on the erased map. The automatic threshold is measured "
                                     "before erasing. Å from the map's corner; the numbers separated by spaces, "
                                     "several spheres by \";\" (a comma starts a new entry).",
                   section="Regions"),
    })

TYPES["DensityModify"] = dict(
    name="Density modification",
    blurb="Improves a map from its two half maps: flattens the solvent and pulls each half map's density values "
          "toward the density distribution of protein structures (a table from public X-ray structures, or one "
          "fitted to the half itself - chosen per map), then keeps what the other half confirms (after Terwilliger "
          "et al. 2020). The FSC it reports is cross-validated against the untouched other half.",
    needs="Two half maps: a 3D refinement (or one class of a classification), a Sharpen job of one, or an imported "
          "map with its half maps.",
    typical="After refinement, for model building: often a few tenths of an Å better by map-to-model FSC.",
    inputs={"maps": I("Half maps", "The job whose half maps are modified: a refinement, a Sharpen job, an imported "
                                   "map with half maps, ...")},
    fields={
        "mask": B("Solvent mask", "Automatic: made from the half maps. Input's: the refinement's or the Sharpen "
                                 "job's mask. Or a Create mask job number / .mrc path.",
                  choices=[["auto", "Automatic"], ["input", "Input job's mask"]], free=True, job_types=MASK_JOBS),
        "cls": B("Class", "For a job with several maps: the class (1-based). 0: the class with most particles."),
        "components": F("Density prior components", "Gaussians describing the protein density values (inside "
                                                     "the mask).", section="Density modification"),
        "b_factor": F("B-factor (Å²)", "Sharpening of the map the density prior works on and of the final map "
                                       "(negative sharpens). 0: automatic from a Guinier fit, as Sharpen.",
                      section="Density modification"),
        "fit_from_a": F("B-factor fit from (Å)", "The Guinier fit runs from this resolution to the map's.",
                        section="Density modification"),
        "smooth_shells": F("Shell smoothing", "The per-resolution-shell statistics are averaged over this many "
                                              "neighbouring shells on each side.", section="Density modification"),
        "protein_lowpass_a": F("Protein mask low-pass (Å)", "Each half map's own protein / solvent boundary for the "
                                                            "density prior, from that half low-passed to this "
                                                            "resolution. 0: max(6 Å, 2 × the resolution); negative: "
                                                            "the solvent mask.", section="Density modification"),
        "protein_extend_a": F("Protein mask extension (Å)", "The protein mask grown by this much.",
                              section="Density modification"),
        "protein_soft_a": F("Protein mask soft edge (Å)", "Width of its soft edge.", section="Density modification"),
        "filter_power": F("Filter power", "The map the density prior works on: each half sharpened and weighted by "
                                          "its FSC to this power (1: the plain FSC weighting; 0.5 keeps more "
                                          "high-resolution signal).", section="Density modification"),
        "local_scale_a": F("Local scale window (Å)", "Inside the protein, values are divided by their local signal "
                                                     "level (measured in a window of this size) before the prior, so "
                                                     "a weaker domain is not taken for low density. 0: off.",
                           section="Density modification"),
        "local_scale_floor": F("Local scale floor", "The local signal level at least this share of the protein's.",
                               section="Density modification"),
        "local_center_a": F("Local mean removed (Å, experimental)",
                            # (16 A gave small gains in map-model FSC on three of the data sets measured)
                            "Experimental: the protein prior is fitted to the density minus its own half map's smooth "
                            "local mean (a window of this size), which is added back after. 0: off. 16 Å is a "
                            "reasonable value to try.", section="Density modification"),
        "extend_to": F("Extend past the FSC (× resolution)", "The map the prior works on continued past the end "
                                                            "of the half maps' FSC up to this fraction of the "
                                                            "resolution, at a small weight. 0: off.",
                       section="Density modification"),
        "extend_weight": F("Extension weight", "The weight of those shells.", section="Density modification"),
        "split_weights": F("Separate weights for protein and solvent", "The per-shell weights that combine the "
                                                                       "modified and the original half are measured "
                                                                       "apart in the protein and in the rest of the "
                                                                       "mask (detergent, disordered parts).",
                           section="Density modification"),
        "prior": F("Density prior", "The distribution the protein's density values are pulled toward. Automatic: "
                                    "the library at 0.8 and 0.65 × the resolution and the self-fitted prior are all "
                                    "run and the one whose modified halves agree best with the other untouched half "
                                    "just past the resolution is kept (about 3× the time). Library: the density "
                                    "histogram of protein model maps (public X-ray structures). Self-fitted: a "
                                    "mixture fitted to the half itself (the only prior of earlier versions).",
                   choices=[["auto", "Automatic (library or self-fitted, per map)"], ["library", "Library"],
                            ["self", "Self-fitted"]], section="Density modification"),
        "target_ratio": F("Library resolution (× resolution)", "The library histogram is taken at this multiple of "
                                                              "the map's resolution (a sharper map than the half's). Used "
                                                              "by prior library, and by automatic candidates given "
                                                              "without a ratio; the default automatic candidates are "
                                                              "fixed (library 0.8 and 0.65, self-fitted).",
                          section="Density modification", bounds=(0.3, 2.0)),
        "target_envelope_a": F("Library region (Å)", "The library's values within this distance of an atom (1.5, "
                                                     "2.5 or 3.5 Å).", section="Density modification",
                               bounds=(1.0, 4.0)),
        "auto_candidates": F("Automatic candidates", "The priors the automatic choice tries.",
                             choices=[["", "Library 0.8 and 0.65, self-fitted"],
                                      ["library:1.0,library:0.8,self", "Library 1.0 and 0.8, self-fitted"],
                                      ["library:0.8,self", "Library 0.8, self-fitted"],
                                      ["library:0.8,library:0.65", "Library 0.8 and 0.65"]],
                             section="Density modification"),
        "target_gain": F("Library spread", "The library histogram's spread relative to the half's own signal "
                                           "(1: the same).", section="Density modification", bounds=(0.5, 2.0)),
        "target_local": F("Library per region (experimental)", "A library model per region at that region's local "
                                                               "resolution (measured from both half maps), blended "
                                                               "between levels. Measured within ±0.004 of one model.",
                          section="Density modification"),
        "target_levels": F("Regional levels", "The number of library resolutions per-region models are blended "
                                              "between.", section="Density modification", bounds=(2, 6)),
        "band_levels": F("Library per resolution band (experimental)", "A library model per resolution band (2-4 "
                                                                       "nested low-passes); 0: off.",
                         section="Density modification", bounds=(0, 4)),
        "adaptive_stats": F("Adaptive shell windows", "The combination's per-shell statistics are averaged over a "
                                                      "window that widens where a shell's signal is weak, until it is "
                                                      "measured.", section="Density modification"),
        "adaptive_z": F("Adaptive window threshold", "The window widens until the signal power is this many "
                                                     "standard errors above zero.", section="Density modification",
                        bounds=(0.5, 10.0)),
        "adaptive_max": F("Adaptive window limit", "At most ± this many shells.", section="Density modification",
                          bounds=(0, 40)),
        "reach_ratio": F("Prior input reach (× resolution)", "The map the prior works on continued past the end of "
                                                             "the half maps' FSC to this multiple of the resolution, "
                                                             "weighted by the FSC's fitted fall-off. 0: off.",
                         section="Density modification", bounds=(0.0, 1.0)),
        "final_filter": F("Final map filter", "Matched: each resolution shell gets the input map's own amplitude "
                                              "(after Sharpen's filter), so the map changes in content, not "
                                              "sharpening. Cross-validated: Sharpen's filter with the cross-validated "
                                              "FSC (the filter of earlier versions).",
                          choices=[["match_input", "Matched to the input map"], ["cv", "Cross-validated FSC"],
                                   ["cv_input_cut", "Cross-validated FSC, cut at the input resolution"],
                                   ["input", "Input FSC"]], section="Density modification"),
        "final_filter_extend": F("Extend the matched filter", "With the matched filter: past the input's resolution "
                                                              "the cross-validated filter, to its crossing.",
                                 section="Density modification"),
        "extrapolate": F("Extrapolate past the verifiable shells (experimental)",
                         "Past the shells the other half map can verify, weights from the trend of the modified "
                         "half's gain (a lower confidence bound). The final map's filter cuts those shells unless the "
                         "next setting is on; they are in the unsharpened map.",
                         section="Density modification"),
        "extrapolate_ratio": F("Extrapolate to (× resolution)", "How far the extrapolated weights reach.",
                               section="Density modification", bounds=(0.3, 1.0)),
        "extrapolate_z": F("Extrapolation confidence", "Standard errors below the fitted trend.",
                           section="Density modification", bounds=(0.0, 5.0)),
        "extrapolate_filter": F("Extrapolated shells in the final map", "With extrapolate: the final map's filter "
                                                                         "continued into those shells with their "
                                                                         "modelled FSC (the reported resolution is "
                                                                         "unchanged).", section="Density modification"),
        "protein_mass_kda": F("Protein mass (kDa)", "Optional: the mass of the particle's protein (e.g. from its "
                                                   "sequence). The protein region of each half is then set to hold "
                                                   "that volume (1.21 Å³ per Da); the rest of the mask (micelle, "
                                                   "disordered parts) is treated apart. 0: from the map alone.",
                              section="Density modification", bounds=(0.0, None)),
        "box_margin_a": F("Box to the particle (Å, experimental)", "Modify only the cube around the solvent mask "
                                                                   "with this margin on every side (less empty "
                                                                   "volume); 0: the whole box.",
                          section="Density modification", bounds=(0.0, None)),
        "aniso_prior": F("Remove anisotropy before the prior", "The map the prior works on with the half maps' "
                                                               "direction-dependent fall-off removed (the mean "
                                                               "B-factor kept).", section="Density modification"),
        "cycles": F("Cycles", "Modification cycles; from the second on the prior works on the last cycle's "
                              "halves. 1 is best on the data measured.", section="Density modification",
                    bounds=(1, 5)),
        "cv_split": F("Checkerboard weights", "Fit each Fourier voxel's combination weights on the other half of the "
                                              "voxels (alternate ones), so past the lowest three shells (fitted on all "
                                              "their voxels, too few to split) the cross-validated FSC is measured on "
                                              "voxels the weights were not fitted to. It gives results comparable to "
                                              "fitting on all voxels.",
                      section="Density modification"),
    })

TYPES["Sharpen"] = dict(
    name="Sharpen and local resolution",
    blurb="Masks the half maps, computes the corrected FSC resolution, applies a B-factor and measures the local "
          "resolution (localres.mrc, a locally filtered map; Rosenthal & Henderson 2003, Cardone et al. 2013). The map page "
          "colours the map by local resolution.",
    needs="Two half maps: a 3D refinement (or one class of a classification), or an imported map with its half maps.",
    typical="At the end of refinement (refinement jobs already sharpen their own maps; use this for another mask, "
            "B-factor or local-resolution window, or when a refinement has no local-resolution map).",
    inputs={"refine": I("Half maps from", "The job whose half maps are sharpened: a refinement (for a job with "
                                          "classes, set the class), an imported map with half maps, ...")},
    fields={
        "b_factor": B("B-factor (Å²)", "Applied B-factor; negative sharpens (RELION's sign). 0: automatic from a "
                                      "Guinier fit."),
        "auto_b": F("Estimate B when zero", "On: B-factor 0 estimates it. Off: B-factor 0 applies no sharpening.",
                    section="B-factor"),
        "mask": B("Mask", "Automatic: the mask of the job the half maps come from - a refinement's own mask (the one "
                          "its resolution is reported in, as its own sharpening), an imported map's mask - or, when it "
                          "has none, one made from the half maps (the job warns); a subtomogram refinement that wrote "
                          "fsc_mask.mrc: its mask.mrc, which can be its last iteration's mask rather than the mask "
                          "of its headline resolution (the job notes it). From the half maps: always made "
                          "from the half maps. Refinement's: the input job's mask. Or a Create mask job number / .mrc "
                          "path.",
                  choices=[["auto", "Automatic"], ["halves", "From the half maps"], ["refine", "Refinement's mask"]],
                  free=True,
                  job_types=MASK_JOBS),
        "cls": B("Class", "For a job with several maps: the class (1-based) to sharpen."),
        "mtf": B("Detector MTF file", "Detector MTF (RELION .star; RELION ships them in relion/data/, e.g. "
                                      "mtf_k2_300kV.star). The map is divided by it before sharpening. Empty: "
                                      "no correction. auto: the detector from the movies and RELION's curve from a "
                                      "RELION installation (none if not found); ideal: an ideal counting detector "
                                      "(upper bound).", choices=[["", "None"], ["auto", "Automatic"], ["ideal", "Ideal counting detector"]], free=True),
        "local_res": B("Local resolution", "Also compute the local resolution map (localres.mrc) and a map filtered "
                                           "at every voxel to it (localres_filtered.mrc). Near Nyquist the finest "
                                           "values are bounds (the job warns)."),
        "resolution_a": F("Low-pass resolution (Å)", "Low-pass of the sharpened map. 0: the corrected masked FSC at "
                                                     "0.143.", section="Filter"),
        "fit_from_a": F("B-factor fit from (Å)", "Lowest spatial frequency used in the Guinier fit.",
                        section="B-factor"),
        "fit_to_a": F("B-factor fit to (Å)", "The B-factor is fitted up to this resolution (independent of the display "
                      "low-pass); 0 = the measured resolution for empirical fitting, Nyquist for RELION fitting.", section="B-factor"),
        "fit_method": F("B-factor method", "Empirical: masked RMS amplitude. RELION: unmasked mean amplitude, "
                        "FSC weighted when FSC weighting is enabled.", section="B-factor",
                        choices=[["empirical", "Empirical"], ["relion", "RELION"]]),
        "fit_weighted": F("Fit on FSC-weighted amplitudes", "Also weight the empirical amplitude fit by the corrected FSC.",
                          section="B-factor"),
        "fsc_weight": F("FSC weighting", "Weight each resolution shell by its FSC (RELION).", section="Filter"),
        "edge_shells": F("Low-pass edge (shells)", "Width of the soft edge of the low-pass, in Fourier shells.",
                         section="Filter"),
        "anisotropic": F("Directional filter (experimental)",
                 # (measured neutral to worse against the truth)
                 "Experimental: the filter cone by cone from the directional FSC. Off by default: it can "
                 "make the map worse.",
                 section="Filter"),
        "pocs": F("Missing-cone fill (experimental)",
                 "Experimental: fills a missing cone of the half maps (mask, positivity, symmetry). "
                 "Its FSC is not a validated resolution: it rose while the map against the truth got "
                 "worse. Refuses when no cone is found.",
                 section="Filter"),
        "pocs_iters": F("Missing-cone fill iterations (experimental)",
                 "Iterations of the experimental missing-cone fill.",
                 section="Filter"),
        "pocs_cone_angle": F("Missing-cone half-angle (°, experimental)",
                 "Half-angle of the cone the experimental fill replaces, about the axis found from the "
                 "directional FSC. 0: estimated from it too.",
                 section="Filter"),
        "mtf_apix": F("MTF pixel size (Å)", "Pixel size the MTF refers to (the detector's pixel, before binning). 0: "
                                           "the half maps' pixel size.", section="Filter"),
        "local_window_a": F("Local resolution window (Å)", "Window size. 0: about 7 × the resolution.",
                            section="Local resolution"),
        "local_memory_mb": F("Local working memory (MiB)", "Budget for local-resolution batches; also limited by "
                             "available memory. Input maps and output grids are additional.", section="Local resolution"),
        "local": F("Local sharpening", "Also write sharpened_local.mrc: each region's amplitude falloff brought to a "
                   "reference and cut at the region's own local resolution. Model-free: a generic atomic profile. "
                   "Model: the falloff of the model's map (local model), so the map leans towards that model.",
                   section="Local resolution",
                   choices=[["off", "Off"], ["model_free", "Model-free"], ["model", "From a model"]]),
        "local_model": F("Local sharpening model", "For model-based local sharpening: the atomic model in the half "
                         "maps' frame (a job holding one, or a .pdb / .cif file).", section="Local resolution"),
    })

TYPES["Subtract"] = dict(
    name="Particle subtraction",
    blurb="Removes part of the map from every particle at its pose: everything outside a mask (one region kept) or "
          "everything inside it (a micelle, a nanodisc, a Fab removed); optionally symmetry-expands, re-centres on the "
          "region kept and re-boxes. Revert gives back the original particles of a subtraction, with their poses.",
    needs="Particles, the refinement whose poses and map are used, and a mask made on that map. Revert: subtracted "
          "particles (or a refinement, classification or selection of them).",
    typical="Before focused 3D classification or local refinement of one region; to remove a micelle or a nanodisc "
            "before 2D or 3D work on the protein; revert after focused work, to go on with whole particles.",
    inputs={"particles": I("Particles", "The particles to subtract (revert: subtracted particles)."),
            "poses": I("Refinement", "The refinement whose poses, half sets and map are used (a Symmetry expansion: "
                                     "per copy). Revert: the poses carried back to the original particles."),
            "mask": I("Mask", "A Create mask job made on that refinement's map. What it marks is set by 'The mask "
                              "marks': the region to keep, or the density to remove. None with revert.")},
    fields={
        "mask_marks": B("The mask marks", "What the mask is. The region to keep: the map outside the mask is "
                                          "subtracted (one domain, one subunit). The density to remove: the map "
                                          "inside the mask is subtracted (a micelle, a nanodisc, a Fab) and the rest "
                                          "of the particle is kept.",
                        choices=[["keep", "the region to keep (the map outside it is subtracted)"],
                                 ["remove", "the density to remove (the map inside it is subtracted)"]]),
        "revert": B("Revert to the original particles", "Instead of subtracting: the original, unsubtracted images of "
                                                         "these particles in their original box, with the poses of "
                                                         "the poses job carried back to that box. No image is "
                                                         "written."),
        "copies": B("Symmetry copies (revert)", "Symmetry-expanded rows: the best-fitting copy of each particle, "
                                                "turned back to a pose of the whole particle; or every copy as a pose "
                                                "of the original image.",
                    choices=[["best", "one pose per particle (best copy)"], ["all", "every copy"]]),
        "sym_expand": B("Symmetry expansion", "Each particle once per symmetry operator of this point group, each copy "
                                              "keeping the region at its own symmetry position. C1: no expansion.",
                        choices=SYM_CHOICES, free=True),
        "recentre": B("Re-centre on the region kept", "Centre each new box on the centre of the region kept at the "
                                                       "particle's pose."),
        "box": B("New box size (px)", "Box of the new particles (even), cut around the new centre. 0: the particles' "
                                      "box."),
        "subtract": F("Subtract", "Subtract the map outside the mask (inside it when the mask marks the density to "
                                  "remove). Off: only expand, re-centre and re-box.",
                      section="Subtraction"),
        "pad": F("Model box (x the box)", "Each image's model (projection, CTF, shift) is made in a box this many "
                                          "times larger and cut to the particle box, as the image was cut from its "
                                          "micrograph: density near the edge is neither wrapped round by the CTF nor "
                                          "by the shift. 1: in the particle box.", section="Subtraction",
                 step=0.5),
        "res_a": F("Map resolution (Å)", "The map is low-passed to this before projection. 0: the refinement's "
                                         "resolution.", section="Subtraction"),
        "scale": F("Scaling of the projections", "Per particle: a per-shell scale and a per-particle scale of the "
                                                 "projection to each image. Per shell: the per-shell scale only.",
                   section="Subtraction", choices=[["particle", "Per particle"], ["shell", "Per shell only"]]),
        "res_lo_a": F("Scale fit from (Å)", "The scale fits use the band from this resolution to the map "
                                            "resolution.", section="Subtraction"),
        "dtype": MRC_PRECISION("the new particle stacks"),
        "particle_format": PARTICLE_FORMAT("the new particle stacks"),
        "batch": F("Batch size", "Particles per GPU batch (reduced automatically if memory is short).",
                   section="Performance"),
        "gpus": GPUS(multi=False),
    })

TYPES["Reconstruct"] = dict(
    name="Reconstruct from poses",
    blurb="Makes a 3D map from particles at poses another job found, with no alignment or refinement: two "
          "gold-standard half maps, their FSC and a masked, sharpened map.",
    needs="Particle images and 3D poses: a refinement, a 3D classification (all particles or one class), ab initio "
          "3D, high-resolution template matching (its extracted picks), a symmetry expansion or imported poses.",
    typical="To check whether poses are right (e.g. template-matching poses), to see one class at the consensus "
            "poses, or to remake a map at another symmetry, box or resolution limit.",
    inputs={"particles": I("Particles", "The particle images (an extraction, selection, polished or CTF-refined "
                                        "particles), or an alignment job: its particles with its poses (one class "
                                        "of it from its card)."),
            "poses": I("Poses from", "The job whose 3D poses are used, matched by particle ID. Empty: the particles "
                                     "job's own poses, or for template-matching picks the template-matching job."),
            "compare": I("Compare with", "Optional: a map to compare this reconstruction with (FSC between the two). "
                                         "It must be in the poses' frame, e.g. the map the poses were found on.")},
    fields={
        "sym": SYM(),
        "classes": CLASSES,
        "align_classes": F("Align classes by symmetry", "A point group (e.g. C4): with poses from a classification, "
                                                         "each class's poses turned by the operator that brings its "
                                                         "map onto the largest class's, then all reconstructed together "
                                                         "(one partner per particle classified over its symmetric "
                                                         "sites, made one map). The operators are chosen on the maps "
                                                         "to 10 Å, each half set from its own class half maps.",
                           section="Other"),
        "max_res_a": B("Resolution limit (Å)", "Images and maps only to this resolution (Nyquist there); smaller "
                                              "maps, less memory. 0: the particles' own Nyquist."),
        "box_px": F("Map box (px)", "Working box of the maps (images Fourier-cropped): another way to set the "
                                    "resolution limit. 0: from the resolution limit.", section="Resolution"),
        "halves": B("Half sets", "Auto: the poses' own gold-standard half sets where they have them (a particle stays "
                                 "in the half it was aligned in), else a random split. Random: always a new split.",
                    choices=[["auto", "auto"], ["random", "random"]]),
        "seed": F("Random seed", "The random half split.", section="Other"),
        "min_fit": B("Minimum pose score", "Only particles whose pose score is at least this (template matching: the "
                                          "z-score). 0: every particle."),
        "omit_composite": F("Omit composite map", "Poses from template matching: a check of template bias region by "
                                                  "region. The atomic model (fitted into the template) is cut into "
                                                  "segments; for each, the picks' poses are refined on the micrographs "
                                                  "against the template without that segment and the particles "
                                                  "reconstructed; the regions are stitched into composite_omit.mrc. "
                                                  "Per segment the density left in the region (1 - Omega) against a "
                                                  "full-template arm. It covers the local refinement of the picks the "
                                                  "full template found, not their detection; the omit template keeps "
                                                  "some of the region's density (template_leak, about 0.2); the "
                                                  "composite's FSC is regional, not the structure's resolution. Each "
                                                  "segment costs one refinement of every pick and one reconstruction.",
                            section="Omit composite"),
        "omit_model": F("Model", "The atomic model in the template map's frame: a fitted model job, a PDB id or a "
                                 ".pdb / .cif file. Empty: the template job's own model (a map made from a model).",
                        section="Omit composite"),
        "omit_chains": F("Chains", "Only these chains are cut into segments (e.g. A, B). Empty: all.",
                         section="Omit composite"),
        "omit_residues": F("Residues", "Only these residues, e.g. A:100-300, B:1-50. Empty: all residues of the "
                                       "chains.", section="Omit composite"),
        "omit_segment": F("Residues per segment", "Consecutive residues left out of the template together.",
                          section="Omit composite"),
        "omit_overlap": F("Overlap (residues)", "Residues shared by consecutive segments; overlapping regions are "
                                                "averaged in the composite. 0: none.", section="Omit composite"),
        "omit_radius_a": F("Region radius (Å)", "The omitted region: within this distance of the segment's atoms "
                                                "(+ 2 Å soft edge), at every symmetry copy.", section="Omit composite"),
        "omit_jitter_deg": F("Start offset (°)", "Each pick's pose is moved by this rotation and up to one pixel "
                                                 "before the local refinement, the same in every arm, so the poses are "
                                                 "found again rather than kept. 0: the search's angular step.",
                             section="Omit composite"),
        "omit_max_segments": F("At most segments", "The first this many segments of the model (0: all).",
                               section="Omit composite"),
        "omit_control_a": F("Control from (Å)", "The control composite's half maps have random phases past this "
                                                "resolution (0: where the map's unmasked FSC falls below 0.8).",
                            section="Omit composite"),
        "pose_defocus": F("Defocus from the poses", "When the poses carry their own defocus per particle (template "
                                                    "matching: each pick's best defocus): use it instead of the "
                                                    "micrograph's.", section="CTF"),
        "refocus_a": F("Compact refocused box (Å, experimental)",
                       # (HCN1, EMPIAR-10081, at fixed poses, 208 A from a 333 A extraction: as good as the 333 A box)
                       "Experimental: the particle images are multiplied by their CTF, then cut to a box of this size "
                       "(Å) and whitened, and the map is made in that box; the signal the CTF spreads beyond a compact "
                       "box stays. 0: off. About 1.2-1.3 times the particle size.", section="Reconstruction"),
        "reweight": F("Orientation reweighting (experimental)",
                 # (measured: the map against the truth got worse at true poses)
                 "Experimental: down-weights particles in crowded viewing directions in the reconstruction. It can "
                 "make the map worse: keep it off (the default) unless you are testing it.",
                 section="Reconstruction"),
        "reweight_gamma": F("Reweighting strength (experimental)",
                 "Exponent of the experimental reweighting: 0 none, 0.5 square root, 1 full "
                 "equalisation.",
                 section="Reconstruction"),
        "particle_scale": F("Per-particle contrast scale", "When the poses carry a contrast scale per particle "
                                                           "(3D refinement's): insert each image with it, as the "
                                                           "refinement did. Off: the map differs from the refinement's.",
                            section="CTF"),
        "particle_weights": F("Per-particle weights (B-factor)",
                              "Weight each particle by how far its high-resolution signal reaches: a relative "
                              "B-factor per particle, fitted at its pose against the map of the other quarter of its "
                              "own half set and shrunk toward the population, applied to its CTF. The half maps stay "
                              "independent; costs one more back-projection and projection pass.",
                              section="Reconstruction"),
        "ewald": EWALD("CTF", both="reconstructs flat, +1 and -1 and keeps the best by the corrected masked FSC in "
                                    "the top band (about four times the back-projection time)"),
        "mask": B("Solvent mask", "Automatic: made from the map (noise from the half maps). None: the soft particle "
                                  "sphere only. Or a Create mask job number / .mrc path.",
                  choices=[["auto", "Automatic"], ["none", "None (soft sphere only)"]], free=True,
                  job_types=MASK_JOBS),
        "wiener": F("Wiener filter (fudge)", "> 0: half maps regularised by their own FSC (RELION's tau2 term with "
                                             "this fudge factor; 1 = RELION's default). 0: as 3D refinement makes its "
                                             "maps.", section="Reconstruction"),
        "regulariser": F("Reconstruction regulariser", "How the half maps are solved: 2 % of each shell's mean weight "
                                                       "(the only one).", section="Reconstruction",
                         choices=[["fixed", "Fixed"]]),
        "pad": F("Padding", "Padding of the 3D spectra: 0 automatic (2 when it fits the GPU), 1 or 2.",
                 section="Reconstruction", choices=[[0, "automatic"], [1, "1"], [2, "2"]]),
        "soft_final": F("Soft iteration at the poses", "1: after the reconstruction, one more pass in which each half set "
                                                        "is searched locally against its own half map and each particle "
                                                        "goes in at all its likely orientations, weighted by their "
                                                        "probability. The poses written stay the input's. 0: off.",
                        section="Reconstruction", choices=[[0, "off"], [1, "1"]]),
        "soft_step_deg": F("Soft iteration: angular step (°)", "The local grid's step for that pass; the refinement's "
                                                              "last step (0.5° by default).", section="Reconstruction"),
        "local_reg": F("Locally regularised half maps", "Also writes each half map weighted band by band and region "
                                                        "by region by its own signal-to-noise ratio, from that half "
                                                        "alone (half1_lr / half2_lr); a 3D refinement continued from "
                                                        "this job starts from them.",
                       section="Reconstruction"),
        "local_reg_noise": F("Noise level", "fsc: inside the mask, from the masked half map and the FSC; solvent: "
                                            "from the half map outside the mask.", section="Reconstruction",
                             choices=[["fsc", "Inside the mask, from the FSC"], ["solvent", "From the solvent"]]),
        "local_reg_window": F("Local regularisation window", "The window each band's local power is measured over, "
                                                             "in wavelengths of that band.", section="Reconstruction"),
        "local_reg_power": F("Local regularisation gain exponent", "Gain (2 s / (1 + 2 s)) to this power, s the local "
                                                                   "half-map SNR.", section="Reconstruction"),
        "local_reg_kappa": F("Local regularisation noise margin", "Standard errors of the local power left out "
                                                                  "before the SNR.", section="Reconstruction"),
        "diameter_a": DIAM_3D,
        "compare_class": F("Comparison class", "When the comparison job has classes: the class map to compare with "
                                               "(1-based; 0: the largest).", section="Input"),
        **SHARPEN,
        "gpus": GPUS(),
    })


TYPES["ClassAverages"] = dict(
    name="Class averages from 2D alignments",
    blurb="The 2D classes averaged again from particle images at their stored class, angle and shift, without "
          "classifying again: after CTF refinement or polishing, from an unbinned re-extraction of binned particles, or "
          "for a subset. Shifts follow each particle's box centre if the new extraction moved it. From 3D poses (a "
          "refinement or a selection of one): 2D classes by viewing direction.",
    needs="A 2D classification (or a Select of its classes), or particles with 3D poses, and, optionally, other images "
          "of the same picks.",
    typical="Sharper class averages for a figure or for template picking after re-extracting at the full pixel size.",
    inputs={"class2d": I("Alignments", "A Class2D job (a Select of its classes: only those particles), or particles "
                                       "with 3D poses: a refinement, one class of a 3D classification, a selection of "
                                       "one (also on a latent model) - classes by viewing direction."),
            "particles": I("Particle images", "The images to average (default: the classification's own); any "
                                              "extraction of the same picks.")},
    fields={
        "classes": B("Classes", "Only these classes (1-based numbers): of the Class2D, or of the 3D classification "
                                "the poses come from. Empty: every class."),
        "view_deg": B("View bin (°)", "3D poses: spacing of the viewing-direction bins; each bin is one class."),
        "sym": B("Symmetry", "3D poses: the map's point group, your choice (never applied unless the user states it) - symmetry-related views "
                             "are one class."),
        "max_classes": F("Most classes", "3D poses: the most populated views as classes. 0: every occupied view.",
                         section="Averaging"),
        "shifts": F("Shifts", "Auto: the classification's shifts less the move of each particle's box centre between "
                              "the two extractions. Keep: as classified. Zero: none.", section="Averaging",
                    choices=[["auto", "follow the box centres (auto)"], ["keep", "as classified"], ["zero", "none"]]),
        "wiener": F("Wiener constant", "Regularisation of the CTF-weighted average, relative to the mean CTF² weight "
                                       "(the Class2D's own estimator).", section="Averaging"),
        "max_res_a": B("Finest resolution (Å)", "The averages up to this resolution. 0: the new particles' Nyquist."),
        "diameter_a": F("Mask diameter (Å)", "Circular mask of the averages. 0: the classification's.",
                        section="Averaging"),
        "invert": F("Contrast", "Class: as the classification decided. Auto / no / yes: as in 2D classification.",
                    section="Averaging", choices=[["class", "as classified"], ["auto", "auto"], ["no", "no"],
                                                  ["yes", "invert"]]),
        "gpus": F("GPUs", "auto: one free GPU; any:2, all, or a list like 0,2.", section="Run"),
    })

TYPES["RebalanceViews"] = dict(
    name="Balance viewing directions (experimental)",
    # (on a synthetic preferred-view set the full set's map stayed closer to the truth than the rebalanced one)
    blurb="Experimental: the rebalanced map can be further from the structure than the full set's; compare the two "
          "before using it. Fewer particles from over-full "
          "viewing directions: the views are binned on the sphere, each bin keeps at most a cap (its best particles by "
          "fit, or a random set) and the half sets are kept as they were. The result is a Select job of the kept "
          "particles with their poses, to reconstruct or refine.",
    needs="Particles with 3D poses: a refinement, one class of a classification, or a selection of one.",
    typical="A map from a strongly preferred view (smeared along one direction, low cFAR) whose other views are "
            "present but few; check with Reconstruct from poses against the full set and a random subset of the same "
            "size.",
    inputs={"particles": I("Particles with poses", "A refinement, one class of a classification (\"job:class\"), or a "
                                                   "selection of one.")},
    fields={
        "cap": B("Cap per view", "Percentile: each view bin keeps at most that percentile of the occupied bins' counts. "
                                 "Count: at most a fixed number.",
                 choices=[["percentile", "a percentile of the bins"], ["count", "a number of particles"]]),
        "cap_percentile": B("Percentile", "Cap percentile: lower keeps fewer particles and flattens more (50 = the "
                                          "median bin)."),
        "cap_count": B("Particles per view", "Cap count: the most particles a view bin keeps."),
        "sym": SYM(help="The map's point group: symmetry-related views count as one (your choice, never applied unless the user states it)."),
        "keep": F("Which particles stay", "A bin over its cap keeps its best particles by fit (or the posterior "
                                          "probability), or a random set.", section="Bins",
                  choices=[["best", "the best-fitting"], ["random", "a random set"]]),
        "bin_deg": F("Bin size (°)", "Spacing of the view bins on the sphere (10° = ~400 bins).", section="Bins"),
        "classes": F("Classes", "Poses from a job with classes: only the particles of these classes (1-based).",
                     section="Other"),
        "seed": F("Random seed", "The random choice inside a full bin (keep random, and ties).", section="Other"),
    })

TYPES["ParticleCurve"] = dict(
    name="Particles vs resolution",
    blurb="Reconstructs random subsets of a refinement's particles at their fixed poses and plots 1/d² against ln N "
          "(the Rosenthal-Henderson plot): the B-factor of the data, whether extra particles still help, and how many "
          "a target resolution would take.",
    needs="A refinement or another job with 3D poses, best with its half sets; one class of a 3D classification also works.",
    typical="After 3D refinement, before deciding to collect more data: a straight line says more particles will help, "
            "a flat one says something else limits the map.",
    inputs={"particles": I("Particles", "The particle images, or a refinement: its particles with its poses (one class "
                                        "of it from its card)."),
            "poses": I("Poses from", "The job whose 3D poses are used, matched by particle ID. Empty: the particles "
                                     "job's own poses.")},
    fields={
        "sym": F("Symmetry", "The point group of every subset's map, the same for all. Empty: the symmetry chosen for the "
                             "job the poses come from (C1 for symmetry-expanded poses). It is never applied unless the user states it.",
                 level="basic", choices=[["", "as the poses' job"]] + SYM_CHOICES, free=True),
        "classes": CLASSES,
        "mask": B("Solvent mask", "The one mask of every FSC. Automatic: made once from the full set's map. None: the soft "
                                  "particle sphere only. Or a Create mask job number / .mrc path.",
                  choices=[["auto", "Automatic"], ["none", "None (soft sphere only)"]], free=True,
                  job_types=MASK_JOBS),
        "target_a": B("Target resolution (Å)", "Adds this resolution to the table of predicted particle numbers (and "
                                               "marks it on the plot). 0: only the standard targets."),
        "n_counts": F("Particle counts", "Points on the ladder, log-spaced up to the full set.", section="Ladder"),
        "min_particles": F("Smallest count", "The smallest subset. 0: automatic (1 % of the set, at least 250).",
                           section="Ladder"),
        "draws": F("Draws per count", "Random subsets at each count, so each point shows its spread (the full set has "
                                      "one).", section="Ladder"),
        "seed": F("Random seed", "The random subsets (and the half split when the poses have none).", section="Ladder"),
        "max_res_a": F("Resolution limit (Å)", "Images and maps only to this resolution (Nyquist there); smaller maps, "
                                               "less memory and time. 0: three quarters of the resolution of the job "
                                               "the poses come from.", section="Resolution"),
        "low_res_a": F("Fit: coarsest resolution (Å)", "Counts crossing coarser than this stay out of the fit: below it a "
                                                       "protein's spectrum is not the falling exponential the line "
                                                       "assumes.", section="Resolution"),
        "nyquist_margin": F("Fit: share of Nyquist", "Counts crossing above this share of Nyquist stay out of the fit: "
                                                     "the FSC is capped at the box's edge.", section="Resolution"),
        "refine_subsets": F("Refine each subset", "Also refine the first draw's subsets locally, each from its own half "
                                                  "maps, and draw that curve beside the fixed-pose one: measures how much "
                                                  "the fixed poses flatter small subsets. Much slower.",
                            section="Refinement"),
        "refine_iters": F("Refinement iterations", "Iterations of each such refinement.", section="Refinement"),
        "refine_perturb_deg": F("Start poses moved (°)", "Each such refinement starts from poses moved at random by about "
                                                         "this, its maps low-passed to 8 Å at least: otherwise the poses "
                                                         "stay where they are and nothing is measured.",
                                section="Refinement"),
        "pose_defocus": F("Defocus from the poses", "When the poses carry their own defocus per particle (template "
                                                    "matching): use it instead of the micrograph's.", section="CTF"),
        "pad": F("Padding", "Padding of the 3D spectra: 0 automatic (2 when it fits the GPU), 1 or 2.",
                 section="Reconstruction", choices=[[0, "automatic"], [1, "1"], [2, "2"]]),
        "diameter_a": DIAM_3D,
        "gpus": GPUS(multi=False),
    })


TYPES["Sieve"] = dict(
    name="Particle sieve",
    blurb="Particle sieve: ranks a refinement's particles by how much high-resolution signal of the map each carries "
          "(scored at its pose against the map of the other quarter of its own half set, never the other half set's), "
          "removes the worst share in rounds and keeps the "
          "round whose map, measured in one fixed mask, is best. CryoSieve's idea.",
    needs="A finished 3D refinement with half sets (or local refinement, a reconstruction, one class of a 3D "
          "classification), or CTF-refined / polished particles of one.",
    typical="After a refinement has converged: often far fewer particles give the same map, sometimes a better one. "
            "Then refine the kept particles again and judge the result against an atomic model if you have one: the "
            "kept round was chosen by the same half-map FSC that reports it.",
    inputs={"refine": I("Refinement or particles", "A 3D refinement (or local refinement, reconstruction, a class of "
                        "a 3D classification): its particles and poses. Or a CTF refinement, polishing or selection of "
                        "such particles: those images at the poses of the refinement behind them.")},
    fields={
        "cls": F("Class", "When the refinement has classes: the class whose particles are sieved (1-based; opening "
                          "the class's card sets it).", section="Input"),
        "remove_share": B("Share removed per round", "Share of each half set's remaining particles removed in every "
                                                     "round (0.15 = 15 %). Smaller steps find the best set more "
                                                     "precisely and take more rounds."),
        "max_rounds": B("Rounds at most", "Rounds of scoring, removal and reconstruction at most."),
        "choose": B("Keep", "Best map: rounds are compared in order with the best one so far; a round replaces it when "
                            "its mean FSC in the top band is higher by more than 0.001 and its resolution is at most 0.5 % "
                            "coarser than the best round's and than all particles' (a round measured by another FSC "
                            "than all particles' - the unmasked fallback - never replaces it). Smallest set: the fewest particles whose map is still as good as all "
                            "particles' (CryoSieve's finest subset).",
                    choices=[["best", "Best map"], ["smallest", "Smallest set as good as all"]]),
        "keep_views": B("Keep the views' balance", "Remove the same share from every viewing direction (in each half "
                                                   "set), so rare views are not thinned more than common ones. Use it "
                                                   "when the cFAR of the rounds falls."),
        "mask": B("Mask of every round", "One mask for every round's FSC (a mask that changed with the map would move "
                                         "the numbers by itself). Refinement's: the mask the refinement wrote "
                                         "(automatic when it has none). Automatic: made once from all particles' map. "
                                         "None: the soft particle sphere. Or a Create mask job number / .mrc path.",
                  choices=[["refine", "The refinement's mask"], ["auto", "Automatic, made once"],
                           ["none", "None (soft sphere only)"]], free=True, job_types=MASK_JOBS),
        "patience": F("Rounds without gain", "Stop after this many rounds in a row without a better map.",
                      section="Rounds"),
        "min_particles": F("Fewest particles", "Stop before a round would leave fewer particles than this.",
                           section="Rounds"),
        "highpass_start_a": F("First high-pass (Å)", "The first round scores the particles' agreement with the map "
                                                     "finer than this. 0: 10 x the resolution of all particles (at "
                                                     "least 20 Å).", section="Scoring"),
        "highpass_end_a": F("Last high-pass (Å)", "The last round's high-pass; the rounds between rise in steps. 0: 1.25 "
                                                  "x the current resolution.", section="Scoring"),
        "view_bin_deg": F("View bins (°)", "Spacing of the viewing-direction bins when the views' balance is kept.",
                          section="Scoring"),
        "sym": F("Symmetry", "The point group of every round's map. Empty: the one chosen for the refinement. It is "
                             "never applied unless the user states it.", section="Reconstruction",
                 choices=[["", "as the refinement"]] + SYM_CHOICES, free=True),
        "max_res_a": F("Resolution limit (Å)", "Images and maps only to this resolution (Nyquist there): less memory "
                                               "and time. 0: three quarters of the refinement's resolution.",
                       section="Reconstruction"),
        "directional": F("Directional FSC per round", "Measure the cFAR and sphericity of every round's map, to see "
                                                      "whether the sieve thins some views.", section="Diagnostics"),
        "pad": F("Padding", "Padding of the 3D spectra: 0 automatic (2 when it fits the GPU), 1 or 2.",
                 section="Reconstruction", choices=[[0, "automatic"], [1, "1"], [2, "2"]]),
        "diameter_a": DIAM_3D,
        **SHARPEN,
        "seed": F("Random seed", "The half split when the poses have none, and the particles sampled for the noise.",
                  section="Other"),
        "gpus": GPUS(multi=False),
    })


TYPES["SymExpand"] = dict(
    name="Symmetry expansion",
    blurb="Copies every particle once per symmetry operator, at its symmetry-related pose (no new images), for "
          "focused work on one subunit.",
    needs="Poses from a 3D refinement or classification.",
    typical="After a symmetric refinement; then focused 3D classification or local refinement in C1.",
    inputs={"poses": I("Poses from", "The refinement whose poses are expanded."),
            "particles": I("Particles", "The particles. Empty: the refinement's.")},
    fields={
        "sym": B("Symmetry", "Point group to expand by (required; C1 is no expansion).", choices=SYM_CHOICES[1:],
                 free=True),
        "classes": B("Use only classes", "When the poses come from a Multi-model refinement / 3D classification: "
                                         "only the particles of these classes (1-based). Empty: all."),
        "seed": F("Random seed", "Half-set split for poses without gold-standard halves (all copies of a particle "
                                 "share it).", section="Other"),
    })


TYPES["SubParticles"] = dict(
    name="Sub-particles (localized reconstruction)",
    blurb="Cuts every symmetry copy of one part of a symmetric particle - a vertex, a capsomer, a bound protein - out "
          "of the images as a particle of its own, with its pose and its own defocus, and reconstructs it in a small "
          "box: symmetry-mismatched or flexible parts can then be classified and refined on their own.",
    needs="A symmetric refinement of the whole particles (Refine3D, imported poses ...) and the part's centre on its map.",
    typical="After an icosahedral (or Dn, T, O) refinement: 3D classification in C1 of the vertex sub-particles finds a "
            "unique vertex (a portal); refinement of capsomers with their defocus corrected by height.",
    inputs={"poses": I("Refinement", "The refinement of the whole particles: its poses, half sets and symmetry."),
            "particles": I("Particles", "The particle images. Empty: the refinement's."),
            "map": I("Map", "The map in the refinement's frame, where the sub-particle centre is picked and which is "
                            "subtracted. Empty: the refinement's map."),
            "mask": I("Mask", "Optional: a mask whose centre is a sub-particle (Sub-particle centres \"mask\") and "
                              "whose region the subtraction keeps there.")},
    fields={
        "vectors": B("Sub-particle centres", "Where the part is on the map: pick it on the map (Pick on the map…), "
                                             "or type x, y, z in Å; several parts separated by \";\". \"mask\": the "
                                             "centre of the mask input. A Chimera marker file (.cmm: from the first "
                                             "marker to the last) also works."),
        "origin": F("Typed coordinates from", "Typed x, y, z are measured from the map's corner (as the picker and "
                                              "ChimeraX show a map at the origin) or from the box centre.",
                    section="Sub-particles", choices=[["corner", "the map's corner"], ["centre", "the box centre"]]),
        "group": F("Symmetry of the refinement", "Point group the poses were refined in: its copies of the part are cut "
                                                 "out. Empty: the refinement's own.",
                   section="Sub-particles", choices=[["", "the refinement's"]] + SYM_CHOICES[1:], free=True),
        "snap_deg": F("Snap to a symmetry axis (deg)", "A centre picked within this angle of a symmetry axis (a 5-fold "
                                                       "vertex) is moved onto it. 0: as given.", section="Sub-particles"),
        "unique": F("One sub-particle per position", "Symmetry copies that put the part at the same place (a part on a "
                                                     "symmetry axis) are one sub-particle: 12 vertices of an "
                                                     "icosahedron, not 60.", section="Sub-particles"),
        "random_copy": F("Random copy on an axis", "A part on a symmetry axis is one sub-particle per position; it "
                                                   "takes a random one of the equivalent copies (turned about the "
                                                   "axis), so its views cover every direction in C1 even when the "
                                                   "refinement kept its poses in one asymmetric unit. Off: the first "
                                                   "copy.", section="Sub-particles"),
        "align_z": F("Part's axis along z", "Turn each sub-particle so its direction from the particle centre is its z "
                                            "axis: a local n-fold axis there can be imposed as Cn in later "
                                            "refinements.", section="Sub-particles"),
        "diameter_a": B("Sub-particle diameter (Å)", "Size of the part: its mask, the region kept by the subtraction and "
                                                     "the automatic box. 0: a mask input's size, else a quarter of the "
                                                     "particle."),
        "box": B("Box size (px)", "Box of the sub-particles at the particles' pixel size (even). 0: 1.5 x the diameter."),
        "source": B("Cut from", "The micrographs (the box can reach past the particle's own box) or the particle "
                                "images (when the micrographs are not in the project, or their images carry optics "
                                "corrections applied as they are read).",
                    choices=[["auto", "auto (micrographs when present)"], ["micrographs", "micrographs"],
                             ["particles", "particle images"]]),
        "subtract": B("Subtract the rest of the particle", "Remove the map's projection outside the part from each "
                                                           "sub-particle (as Particle subtraction)."),
        "subtract_res_a": F("Subtracted map resolution (Å)", "The map is low-passed to this before it is subtracted. 0: "
                                                             "its resolution, at least 2.5 pixels and 4 Å.",
                            section="Subtraction"),
        "height_defocus": F("Defocus by height", "Correct each sub-particle's defocus by its height along the beam "
                                                 "(important for large particles at high resolution).",
                            section="Sub-particles"),
        # (measured on EMPIAR-10455: the other sign was worse than no correction)
        "height_sign": F("Height sign", "Defocus + sign x height along the beam: +1 by default; the wrong sign is "
                                        "worse than no correction. A map of the wrong hand reverses it: compare both "
                                        "to test the hand.", section="Sub-particles",
                         choices=[[-1, "-1"], [1, "+1"]]),
        "min_angle_deg": F("Smallest angle to the beam (deg)", "Keep sub-particles whose direction makes at least this "
                                                                "angle with the beam (0: seen end-on at the top or bottom "
                                                                "of the particle, 90: at its side).", section="Filters"),
        "max_angle_deg": F("Largest angle to the beam (deg)", "... and at most this angle.", section="Filters"),
        "overlap_a": F("Overlap distance (Å)", "Drop sub-particles whose projected centre is closer than this to "
                                               "another of the same particle (both). 0: keep all.", section="Filters"),
        "inside": F("Box inside the image", "Drop sub-particles whose box leaves the micrograph (or the particle box).",
                    section="Filters"),
        "max_particles": F("Use at most (particles)", "A random subset of the particles (0: all): each gives up to one "
                                                      "sub-particle per symmetry copy.", section="Filters"),
        "reconstruct": F("Reconstruct", "Reconstruct the sub-particles at their poses (the localized reconstruction) so "
                                        "refinements and classifications can start from it.", section="Reconstruction"),
        "local_sym": F("Symmetry of the sub-particle map", "Point group imposed on that reconstruction (about the part's "
                                                           "z axis). C1 for a symmetry-mismatched part.",
                       section="Reconstruction", choices=SYM_CHOICES[:8], free=True),
        "max_res_a": F("Finest resolution loaded (Å)", "Images are read up to this resolution; 0 = Nyquist.", section="Reconstruction"),
        **SHARPEN,
        "seed": SEED,
        "dtype": MRC_PRECISION("the sub-particle stacks"),
        "particle_format": PARTICLE_FORMAT("the sub-particle stacks"),
        "batch": F("Batch size", "Sub-particles per GPU batch.", section="Performance"),
        "gpus": GPUS(multi=False),
    })


TYPES["VolumeTools"] = dict(
    name="Map tools",
    blurb="One operation on a map (and its half maps): move it in its box, crop or pad it about a point, flip the "
          "hand, resample, low-pass or B-factor filter, invert the contrast, symmetrise with a point group you give, "
          "subtract or add another map, list its statistics, align it (or several maps) onto a reference - moving the "
          "particles' poses with the map when asked - stitch focused refinements into a composite map, fetch a map "
          "from the EMDB, or show the map's local scale and a copy with weak regions amplified or attenuated for "
          "viewing.",
    needs="A job with a map (or an .mrc file); align / arithmetic: a reference map; composite: Local refinement jobs.",
    typical="To put the part of interest at the box centre before a focused refinement, after ab initio (wrong hand), "
            "to compare with a published map, or to combine focused refinements.",
    inputs={"map": I("Map", "The job whose map is used. Empty: the .mrc file in Map file (or an EMDB download)."),
            "reference": I("Reference map", "Align: the map the input is aligned onto. Arithmetic: the map subtracted "
                                            "from (or added to) the input."),
            "maps": I("More maps to align", "Align: further maps aligned onto the same reference, each into a Map "
                                            "tools job of its own."),
            "locals": I("Focused maps", "Composite: the Local refinement jobs whose focused maps are stitched into the "
                                        "map.")},
    fields={
        "operation": B("Operation", "What is done to the map.",
                       choices=[["shift", "Move the map in its box"], ["crop_pad", "Crop or pad about a point"],
                                ["flip_hand", "Flip hand"], ["resample", "Resample (pixel size / box)"],
                                ["filter", "Low-pass / B-factor filter"], ["invert", "Invert the contrast"],
                                ["symmetrize", "Symmetrise (a point group you give)"],
                                ["arithmetic", "Subtract / add a map"], ["stats", "Statistics"],
                                ["align", "Align onto a reference"], ["composite", "Composite map"],
                                ["fetch_emdb", "Fetch from the EMDB"],
                                ["local_scale", "Local scale (for display)"],
                                ["amplify", "Amplify weak regions (for display)"],
                                ["attenuate", "Attenuate weak regions (for display)"]]),
        "map_path": B("Map file", "An .mrc file instead of the map input (absolute, or relative to the project)."),
        "cls": B("Class", "For a job with several maps: the class (1-based). 0: the class with most particles."),
        "shift_x": B("Move x", "Move: how far the density moves along x, in the units below (+ = towards higher x). "
                               "Box, pixel size and header origin stay as they are."),
        "shift_y": B("Move y", "Move: how far the density moves along y."),
        "shift_z": B("Move z", "Move: how far the density moves along z (e.g. -20 Å lowers it by 20 Å)."),
        "shift_units": B("Units", "Move / crop: the move in Å or in pixels of the map.",
                         choices=[["A", "Å"], ["px", "pixels"]]),
        "centre_on": B("Centre on", "Move: first put this point at the box centre, then move by the amounts above. "
                                    "Crop / pad: the new box is centred on it (minus the amounts above).",
                       choices=[["none", "nothing (the box centre)"], ["com", "the centre of mass"],
                                ["mask", "the mask's centre"], ["point", "a point (below)"]]),
        "centre_point": B("Centre point", "Centre on a point: x, y, z in Å from the map's corner (as ChimeraX shows a "
                                          "map at the origin); Pick a point on the map in the preview fills it."),
        "shift_mode": F("How to move", "Fourier: an exact shift by any fraction of a pixel (density leaving one face "
                                       "comes in at the other). Whole pixels: the map is rolled by whole voxels, no "
                                       "interpolation.", section="Move",
                        choices=[["fourier", "exact, sub-pixel (Fourier)"], ["roll", "whole pixels"]]),
        "edge_margin_a": F("Edge margin (Å)", "Move / crop: warn when density ends up closer than this to the box edge "
                                              "(or wraps round).", section="Move"),
        "move_poses": F("Move the particles' poses too", "Move / crop / align a refinement's map: write its particles' "
                                                          "poses moved with the map, so a Reconstruct or refinement "
                                                          "from this job matches the new map and Extract re-centres "
                                                          "the boxes on it. On by default; nothing is written when no "
                                                          "particles are behind the map.", section="Move"),
        "apix": B("New pixel size (Å)", "Resample: the pixel size of the new map. 0: unchanged."),
        "box": B("New box (px)", "Resample: the box of the new map (0: the same field of view). Crop / pad: the new "
                                 "box."),
        "filter_res_a": B("Low-pass to (Å)", "Filter: the resolution of a soft low-pass (0: none)."),
        "bfactor": B("B-factor (Å²)", "Filter: a positive B blurs, a negative one sharpens (0: none)."),
        "sym": SYM(help="Symmetrise: the point group averaged over (your choice, never applied unless the user states it); the job reports how "
                        "well each operator matches the map."),
        "arith": B("Arithmetic", "Subtract: the map minus the scaled reference. Add: the two summed. Match: the "
                                 "reference scaled to the map.",
                   choices=[["subtract", "map − reference"], ["add", "map + reference"],
                            ["match", "reference scaled to the map"]]),
        "arith_scale": F("Fit the scale", "Arithmetic: scale (and offset) the reference to the map by least squares "
                                          "inside the mask first.", section="Arithmetic"),
        "contour": F("Contour level", "Statistics: the volume and mass enclosed at this level (0: an automatic "
                                      "level).", section="Statistics"),
        "mass_kda": F("Mass (kDa)", "Statistics: the level enclosing this mass of protein (0: not computed).",
                      section="Statistics"),
        "reference_path": B("Reference file", "Align / arithmetic: an .mrc file instead of the reference input."),
        "maps": F("More maps to align", "Align: further maps (job numbers, \"job:class\") aligned onto the same "
                                        "reference, each into a job of its own.", section="Alignment"),
        "check_hand": B("Check the hand", "Align: also try the mirrored map and keep the hand that fits better."),
        "local": F("Local search only", "Align: the maps are already close (e.g. a focused map and its consensus): "
                                        "search only near the current orientation.", section="Alignment"),
        "max_angle_deg": F("Local search range (°)", "Align with local search: how far the orientation is searched.",
                           section="Alignment"),
        "mask": F("Mask", "Align: a Create mask job or .mrc (on the reference) for the comparison and a masked FSC. "
                          "Centre on the mask: its centre. Arithmetic: where the scale is fitted. Statistics: the "
                          "values inside it.", section="Alignment", free=True, job_types=MASK_JOBS),
        "locals": B("Focused maps", "Composite: the Local refinement jobs (numbers, e.g. \"12, 15\") whose maps go "
                                    "into the composite."),
        "local_masks": F("Masks of the focused maps", "Composite: one mask per focused map (Create mask jobs or .mrc). "
                                                      "Empty: each job's own mask.", section="Composite"),
        "match_scale": F("Match the scale", "Composite: scale each focused map to the consensus by the density inside "
                                            "its mask, so the joins show no steps.", section="Composite"),
        "align_locals": F("Align the focused maps", "Composite: align each focused map onto the consensus inside its "
                                                    "mask first (local search).", section="Composite"),
        "halves": F("Half maps too", "Apply the operation to the half maps as well (when the input has them), so the "
                                     "result can be sharpened or used for local resolution.", section="Output"),
        "emdb_id": B("EMDB entry", "Fetch: the entry number (e.g. 11638 or EMD-11638); its half maps come too when "
                                   "deposited."),
        "scale_gamma": B("Strength (gamma)", "Amplify / attenuate: how strongly weak regions are brought towards the "
                                             "strongest region's level (amplify) or pushed further below it "
                                             "(attenuate). 1 changes nothing. The map is for viewing only: it holds no "
                                             "information the input lacks, and refinement, FSC and validation should "
                                             "use the input map."),
        "scale_cap": F("Largest factor", "Amplify: no voxel is multiplied by more than this.", section="Local scale"),
        "scale_lowpass_a": F("Low-pass for the scale (Å)", "Local scale / amplify / attenuate: the local scale is "
                                                           "measured on a copy low-passed to this resolution, coarser "
                                                           "than the map's, so that a region of lower resolution is not "
                                                           "read as a region of lower scale.", section="Local scale"),
        "scale_kernel_a": F("Region size (Å)", "Local scale / amplify / attenuate: the diameter of the region whose "
                                               "highest value sets a voxel's level. 0: twice the low-pass above.",
                            section="Local scale"),
        "solvent_guard": F("Leave the solvent alone", "Amplify / attenuate: change each voxel in proportion to how "
                                                      "unlikely its value is for solvent, so that the solvent's noise "
                                                      "is not amplified. Off: every voxel is changed.",
                           section="Local scale"),
    })

TYPES["HelicalSymmetry"] = dict(
    name="Helical symmetry",
    blurb="Lists candidate helical symmetries (rise and twist per subunit, point group about the axis) from what you "
          "give it, and keeps the one you choose for a helical refinement. Filament segments: the layer lines of the "
          "sum of their power spectra are indexed, and a 2D classification's class averages are scanned over the rise "
          "and twist window, each candidate scored by how well it predicts held-out views. A map: the layer lines of "
          "its side views are indexed and its cylindrical autocorrelation is searched, candidates listed as families "
          "(a screw and its multiples) and the map symmetrised with the best. Given both, the layer-line candidates "
          "join the map search.",
    needs="Filament segments (a 2D classification of them, a selection of its classes, or their extraction), a map of "
          "the filament (a refinement, ab initio, a class, an EMDB map, or an .mrc file), or both.",
    typical="After the first 2D classification of filament segments, and again on the C1 map before helical "
            "refinement. The candidates are proposals: the symmetry is your choice, and projections do not show the "
            "hand.",
    inputs={"segments": I("Filament segments", "A 2D classification of filament segments (its stored power spectra and "
                                               "class averages are used), a selection of its classes, or their "
                                               "extraction."),
            "map": I("Map", "A map of the filament (for a job with classes, the class). Empty: the .mrc file in Map "
                            "file, or no map."),
            "index": I("Earlier candidates", "Optional: an earlier Helical symmetry job (or a layer-line index) whose "
                                             "candidates join the map search, its chosen symmetry first.")},
    fields={
        "rise_min_a": B("Rise from (Å)", "Smallest rise per subunit, for every method. Rises below half a pixel cannot "
                                         "be seen."),
        "rise_max_a": B("Rise to (Å)", "Largest rise per subunit (in a map search at most 3/4 of the map's length along "
                                       "the axis)."),
        "twist_min_deg": B("Twist from (°)", "Smallest twist per subunit; positive is right-handed. Layer lines and the "
                                            "scan do not see the hand: they take the twist's size over this window."),
        "twist_max_deg": B("Twist to (°)", "Largest twist per subunit."),
        "point_group": B("Symmetry about the axis", "The point group about the helical axis, as you state it: "
                                                    "rise and twist are searched under it, the group itself is not "
                                                    "searched (layer lines and the scan read Dn as Cn).",
                         choices=[["C1", "C1 (none)"], ["C2", "C2"],
                                  ["C3", "C3"], ["C4", "C4"], ["C5", "C5"], ["C6", "C6"], ["D1", "D1 (2-fold across)"],
                                  ["D2", "D2"], ["D3", "D3"]], free=True),
        "radius_a": F("Filament radius (Å)", "The outer radius: it bounds the Bessel orders of the layer lines and the "
                                             "scan, and the density the map search uses. 0: half the picking's filament "
                                             "width, else the class averages' edge (segments) or the map's radial "
                                             "density profile (map).", section="Symmetry"),
        "scan": B("Scan the class averages", "Score every rise and twist in the window by how well it predicts held-out "
                                             "views of the class averages. Automatic: when the segments are a 2D "
                                             "classification or a selection of its classes.",
                  choices=[["auto", "Automatic"], ["on", "Yes"], ["off", "No"]]),
        "map_path": B("Map file", "An .mrc file instead of the map input (absolute, or relative to the project)."),
        "axis": B("Helical axis of the map", "Find: the axis is found in the map and put along z (a map from ab initio "
                                             "or a C1 refinement is at any angle). Map z: the map's z axis through the "
                                             "box centre is the axis (maps from helical refinement or the EMDB).",
                  choices=[["auto", "Find it"], ["z", "The map's z axis"]]),
        "map_layer_lines": B("Layer lines of the map", "Index the layer lines of the map's side views about its axis."),
        "map_search": B("Search the map", "Search the map's cylindrical autocorrelation for the screw, list families and "
                                          "symmetrise the map with the best."),
        "then_refine": B("Then refine", "After a map search, queue the helical refinement of the map's particles with "
                                        "the best candidate. Coarse first: a lattice point of the map coarser than its "
                                        "resolution first, then a search on that map, then the fine refinement. "
                                        "Lattice: the segments from a lattice start (the best layer-line lattice).",
                         choices=[["off", "No"], ["fine", "Yes, with the best candidate"],
                                  ["coarse_first", "Coarse first, then fine"],
                                  ["lattice", "From the best layer-line lattice (no map used)"],
                                  ["auto", "Automatic (the layer-line lattice when the map is coarser than 10 Å; coarse "
                                           "first when it does not resolve the rise)"]]),
        "res_a": F("Finest spacing of the layer lines (Å)", "Segments: the spectra reach this resolution (computed from "
                                                            "the images when the classification's stored ones are "
                                                            "coarser). Map: Fourier-cropped to it. 0: as stored / the "
                                                            "map's own.", section="Layer lines"),
        "consensus": F("Rank by all and the largest classes", "Segments: candidates must explain the layer lines of "
                                                              "all segments and of the largest classes. Off: of all "
                                                              "segments only.", section="Layer lines"),
        "coarse_res_a": F("Coarse operators coarser than (Å)", "Each layer-line candidate lists its coarse operators (k "
                                                               "subunits as one) coarser than this, for a C1 map at that "
                                                               "resolution. 0: the map's resolution, or the spectra's "
                                                               "Nyquist.", section="Layer lines"),
        "azimuths": F("Side views", "The map is projected at this many angles about its axis.", section="Layer lines"),
        "azimuth_groups": F("Groups of views", "Neighbouring side views shown together in this many groups, beside all "
                                               "of them (a projection and the one 180° away share a power spectrum).",
                            section="Layer lines"),
        "scan_res_a": F("Resolution of the scan (Å)", "The class averages are Fourier-cropped to this resolution; finer "
                                                      "costs time and adds noise where the classes hold no signal. 0: "
                                                      "the class averages' own Nyquist.", section="Scan"),
        "max_classes": F("Classes scored", "The largest classes (each with at least 1 % of the segments) scored.",
                         section="Scan"),
        "n_keep": F("Candidates of the scan", "The scan's best local maxima over all point groups, refined on finer "
                                              "grids.", section="Scan"),
        "max_scored": F("Grid points per point group", "Above this many, only the grid points whose lattices best "
                                                       "explain the observed layer lines are scored.", section="Scan"),
        "whiten": F("Weigh the weak layer lines up", "Compare the class averages half-whitened, so the subunits' weak "
                                                     "lines count against the strong lines of the 1-start helix; they "
                                                     "alone tell lattices of one pitch apart.", section="Scan"),
        "cls": F("Class of the map", "For a map job with several classes: the class (1-based). 0: the class with most "
                                     "particles.", section="Map"),
        "lowpass_a": F("Low-pass the map (Å)", "Filter the map to this resolution first. 0: as it is. A rise below the "
                                               "map's resolution cannot be seen.", section="Map"),
        "inner_radius_a": F("Inner radius (Å)", "Map search: density closer to the axis than this is not used (e.g. an "
                                                "empty lumen).", section="Map"),
        "z_fraction": F("Length used", "Map search: central part of the box along the axis used (fraction).",
                        section="Map"),
        "z_percentage": F("Central part for symmetrising", "The symmetrised map is built from this central part of "
                                                           "the box (fraction; RELION's helical_z_percentage).",
                          section="Map"),
        "n_candidates": F("Candidates of the map search", "Rows of the map search's candidate table.", section="Map"),
        "maps": F("Symmetrised maps", "How many of the best families get a symmetrised map (the first is the job's "
                                      "map).", section="Map"),
        "halves": F("Half maps too", "Also symmetrise the input's half maps with the best candidate (when it has them). "
                                     "The half maps are read either way: the model scores use them.", section="Map"),
        "model_score": F("Model scores", "A second opinion on every map-search candidate: a mock lattice of blobs shaped "
                                         "like the map's subunit (fitted on one half map, scored on the other) and each "
                                         "half map symmetrised against the other, as z against random screws (a "
                                         "ranking, not a p-value). Shown as extra columns; never imposed.",
                         section="Model scores"),
        "model_null": F("Random screws", "How many random screws (within the rise and twist window, each refined "
                                         "locally as the candidates are) give the scores' null distribution, per point "
                                         "group.", section="Model scores"),
        "layer_line_candidates": F("Map layer-line candidates searched", "How many lattices indexed from the map's own "
                                                                         "layer lines (each with both hands) join the "
                                                                         "scored candidates. 0: none.",
                                   section="Model scores"),
        "index_candidates": F("Layer-line candidates searched", "How many of the best layer-line candidates of the "
                                                                "segments and of the earlier job (the index input) "
                                                                "join the map search, each with both hands. The map's "
                                                                "own layer lines are shown, not searched. 0: none.",
                              section="Model scores"),
        "coarse_rise_a": F("Coarse rise (Å)", "A coarse operator found at a lower resolution: k subunits taken as one "
                                              "(k x rise). Its k fine candidates are scored on the map. 0: none.",
                           section="Coarse operator"),
        "coarse_twist_deg": F("Coarse twist (°)", "The coarse operator's twist (k x twist, wrapped to -180..180).",
                              section="Coarse operator"),
        "coarse_k": F("k", "Subunits in the coarse operator. 0: every k with a rise of at least the smallest searched.",
                      section="Coarse operator"),
    })

TYPES["HelicalSearch"] = dict(
    name="Helical symmetry search",
    blurb="Finds the helical symmetry of a map: the rise and twist per subunit and the point group about the axis. "
          "Candidates are listed as families (a screw and its multiples), so the true repeat is not mistaken for a "
          "multiple of it; the map is symmetrised with the best one and can start a helical refinement.",
    needs="Any map of a filament (a refinement, ab initio, a class, an EMDB map) or an .mrc file.",
    typical="On a C1 map of filament segments before helical refinement, or to check the symmetry of a deposited "
            "map.",
    inputs={"map": I("Map", "The job whose map is searched (for a job with classes, the class). Empty: the .mrc file "
                            "in Map file."),
            "index": I("Index from 2D", "Optional: a filament 2D classification (or its extraction) whose summed power "
                                        "spectra are indexed (layer lines and Bessel orders); its candidate rises and "
                                        "twists join the search, and the table marks them.")},
    fields={
        "map_path": B("Map file", "An .mrc file instead of the map input (absolute, or relative to the project)."),
        "cls": B("Class", "For a job with several maps: the class (1-based). 0: the class with most particles."),
        "rise_min_a": B("Rise from (Å)", "Smallest rise per subunit searched. Rises below half a pixel cannot be "
                                         "seen."),
        "rise_max_a": B("Rise to (Å)", "Largest rise per subunit searched (at most 3/4 of the map's length along "
                                       "the axis)."),
        "twist_min_deg": B("Twist from (°)", "Smallest twist per subunit searched; positive is right-handed."),
        "twist_max_deg": B("Twist to (°)", "Largest twist per subunit searched."),
        "point_group": B("Symmetry about the axis", "The point group about the helical axis, as you state it: "
                                                    "rise and twist are searched under it, the group itself is not "
                                                    "searched.",
                         choices=[["C1", "C1 (none)"], ["C2", "C2"], ["C3", "C3"],
                                  ["C4", "C4"], ["C5", "C5"], ["C6", "C6"], ["D1", "D1 (2-fold across)"],
                                  ["D2", "D2"], ["D3", "D3"]], free=True),
        "axis": B("Helical axis", "Find: the axis is found in the map and put along z (a map from ab initio or a C1 "
                                  "refinement is at any angle). Map z: the map's z axis through the box centre is "
                                  "the axis (maps from helical refinement or the EMDB).",
                  choices=[["auto", "Find it"], ["z", "The map's z axis"]]),
        "inner_radius_a": F("Inner radius (Å)", "Density closer to the axis than this is not used (e.g. an empty "
                                                "lumen).", section="Region"),
        "outer_radius_a": F("Outer radius (Å)", "Density farther from the axis is not used. 0: from the map's radial "
                                                "density profile.", section="Region"),
        "z_fraction": F("Length used", "Central part of the box along the axis the search uses (fraction).",
                        section="Region"),
        "z_percentage": F("Central part for symmetrising", "The symmetrised map is built from this central part of "
                                                           "the box (fraction; RELION's helical_z_percentage).",
                          section="Region"),
        "lowpass_a": F("Low-pass first (Å)", "Filter the map to this resolution before the search. 0: as it is. A "
                                             "rise below the map's resolution cannot be seen.", section="Region"),
        "n_candidates": F("Candidates listed", "Rows of the candidate table.", section="Output"),
        "maps": F("Symmetrised maps", "How many of the best families get a symmetrised map (the first is the job's "
                                      "map).", section="Output"),
        "halves": F("Half maps too", "Also symmetrise the input's half maps with the best candidate (when it has "
                                     "them). The half maps are read either way: the model scores use them.",
                    section="Output"),
        "model_score": F("Model scores", "A second opinion on every candidate: a mock lattice of blobs shaped like "
                                         "the map's subunit (fitted on one half map, scored on the other) and each "
                                         "half map symmetrised against the other, as z against random screws (a "
                                         "ranking, not a p-value); the map's layer lines add candidates, and beside "
                                         "a detected Cn the C1 search's screws are scored too. Shown as extra "
                                         "columns; never imposed.",
                         section="Model scores"),
        "model_null": F("Random screws", "How many random screws (within the rise and twist window, each refined "
                                         "locally as the candidates are) give the scores' null distribution, per "
                                         "point group.", section="Model scores"),
        "layer_line_candidates": F("Candidates from layer lines", "How many lattices indexed from the map's layer "
                                                                  "lines (each with both hands) join the scored "
                                                                  "candidates. 0: none.", section="Model scores"),
        "index_candidates": F("Candidates from the index", "With an index input: how many of its best candidates "
                                                           "(each with both hands) join the search. 0: none.",
                              section="Index"),
        "coarse_rise_a": F("Coarse rise (Å)", "A coarse operator found at a lower resolution: k subunits taken as one "
                                              "(k x rise). Its k fine candidates are scored on this map. 0: none.",
                           section="Coarse operator"),
        "coarse_twist_deg": F("Coarse twist (°)", "The coarse operator's twist (k x twist, wrapped to -180..180).",
                              section="Coarse operator"),
        "coarse_k": F("k", "Subunits in the coarse operator. 0: every k with a rise of at least the smallest searched.",
                      section="Coarse operator"),
        "then_refine": B("Then refine", "After the search, queue the helical refinement of the map's particles with the "
                                        "best candidate. Coarse first: a lattice point of the map coarser than its "
                                        "resolution first, then a search on that map, then the fine refinement. "
                                        "Lattice: the segments of the index input from a lattice start.",
                         choices=[["off", "No"], ["fine", "Yes, with the best candidate"],
                                  ["coarse_first", "Coarse first, then fine"],
                                  ["lattice", "From the index's best lattice (no map used)"],
                                  ["auto", "Automatic (the index's lattice when the map is coarser than 10 Å; coarse "
                                           "first when it does not resolve the rise)"]]),
    })

TYPES["HelicalIndex"] = dict(
    name="Helical symmetry from layer lines",
    blurb="Lists candidate helical symmetries (rise and twist per subunit, point group about the axis) from the layer "
          "lines of filament power spectra: the sum of the segments' power spectra of a 2D classification, and / or "
          "the side views of a map. You choose one on its page; a helical refinement then takes it as an input.",
    needs="Filament segments (a 2D classification of them, a selection of its classes, or their extraction), a map of "
          "the filament, or both.",
    typical="After the first 2D classification of filament segments, and on a C1 map before helical refinement. The "
            "candidates are proposals: the symmetry is your choice, and a power spectrum does not show the hand.",
    inputs={"segments": I("Filament segments", "A 2D classification of filament segments (its stored power spectra are "
                                               "used), a selection of its classes, or their extraction."),
            "map": I("Map", "Optional: a map of the filament. Its side views about the axis are indexed the same way, "
                            "and the map is shown on the page.")},
    fields={
        "rise_min_a": B("Rise from (Å)", "Smallest rise per subunit indexed."),
        "rise_max_a": B("Rise to (Å)", "Largest rise per subunit indexed."),
        "axis": B("Helical axis of the map", "Find: the long axis of the map's density is put along z (a map from ab "
                                             "initio or a C1 refinement). Map z: the map's z axis is the helical axis "
                                             "(helical refinements, EMDB maps).",
                  choices=[["auto", "Find it"], ["z", "The map's z axis"]]),
        "point_group": F("Symmetry about the axis", "The point group about the helical axis, as you state it (C1 "
                                                    "for a C1 map): only its lattices are indexed.", section="Index",
                         choices=[["C1", "C1 (none)"], ["C2", "C2"],
                                  ["C3", "C3"], ["C4", "C4"], ["C5", "C5"], ["C6", "C6"], ["C7", "C7"], ["C8", "C8"]],
                         free=True),
        "radius_a": F("Filament radius (Å)", "The outer radius that sets which Bessel orders each layer line can hold. "
                                             "0: half the picking's filament width, else the class average's edge "
                                             "(segments) or the map's radial density profile (map).", section="Index"),
        "consensus": F("Rank by all and the largest classes", "Segments: candidates must explain the layer lines of "
                                                              "all segments and of the largest classes. Off: of all "
                                                              "segments only.", section="Index"),
        "coarse_res_a": F("Coarse operators coarser than (Å)", "Each candidate lists its coarse operators (k subunits "
                                                               "as one) coarser than this, for a C1 map at that "
                                                               "resolution. 0: the map's resolution, or the spectra's "
                                                               "Nyquist.", section="Index"),
        "res_a": F("Finest spacing (Å)", "Segments: the spectra reach this resolution (computed from the images when "
                                         "the classification's stored ones are coarser). Map: Fourier-cropped to it. "
                                         "0: as stored / the map's own.", section="Spectra"),
        "cls": F("Class of the map", "For a map job with several classes: the class (1-based). 0: the class with most "
                                     "particles.", section="Map"),
        "azimuths": F("Side views", "The map is projected at this many angles about its axis.", section="Map"),
        "azimuth_groups": F("Groups of views", "Neighbouring side views shown together in this many groups, beside all "
                                               "of them (a projection and the one 180° away share a power spectrum).",
                            section="Map"),
        "lowpass_a": F("Low-pass the map (Å)", "Filter the map to this resolution first. 0: as it is.", section="Map"),
    })

TYPES["HelicalScan"] = dict(
    name="Helical symmetry scan",
    blurb="Scans helical symmetries (rise and twist per subunit, point group about the axis) over a range you give and "
          "ranks them by how well each predicts the filament's 2D class averages: under a candidate, a class average "
          "is a set of views of the helix at known azimuths and heights, and each view is predicted from the others. "
          "The layer lines of the segments' power spectra narrow the scan and are listed beside each candidate. You "
          "choose one on its page; a helical refinement then takes it as an input.",
    needs="A 2D classification of filament segments (or a selection of its classes) with several classes of side "
          "views.",
    typical="When the symmetry is not known, after the first 2D classification of filament segments. The candidates "
            "are proposals: lattices of one pitch, the hand and multiples of a screw are listed as ambiguities, not "
            "decided.",
    inputs={"segments": I("Filament segments", "A 2D classification of filament segments (its class averages and "
                                               "stored power spectra are used), or a selection of its classes.")},
    fields={
        "rise_min_a": B("Rise from (Å)", "Smallest rise per subunit scanned."),
        "rise_max_a": B("Rise to (Å)", "Largest rise per subunit scanned."),
        "twist_min_deg": B("Twist from (°)", "Smallest twist per subunit scanned. A twist and its negative are the "
                                            "same candidate (the hand is not seen in projections)."),
        "twist_max_deg": B("Twist to (°)", "Largest twist per subunit scanned."),
        "point_group": B("Symmetry about the axis", "The point group about the helical axis, as you state it: "
                                                    "only its lattices are scanned.",
                         choices=[["C1", "C1 (none)"], ["C2", "C2"],
                                  ["C3", "C3"], ["C4", "C4"], ["C5", "C5"], ["C6", "C6"], ["C7", "C7"], ["C8", "C8"]],
                         free=True),
        "res_a": F("Resolution of the scan (Å)", "The class averages are Fourier-cropped to this resolution; finer "
                                                 "costs time and adds noise where the classes hold no signal. 0: the "
                                                 "class averages' own Nyquist.", section="Scan"),
        "radius_a": F("Filament radius (Å)", "The outer radius that bounds the Bessel orders at each spatial frequency. "
                                             "0: half the picking's filament width, else the class averages' edge.",
                      section="Scan"),
        "max_classes": F("Classes scored", "The largest classes (each with at least 1 % of the segments) scored.",
                         section="Scan"),
        "n_keep": F("Candidates listed", "The best local maxima over all point groups, refined on finer grids.",
                    section="Scan"),
        "max_scored": F("Grid points per point group", "Above this many, only the grid points whose lattices best "
                                                       "explain the observed layer lines are scored.", section="Scan"),
        "whiten": F("Weigh the weak layer lines up", "Compare the class averages half-whitened, so the subunits' weak "
                                                     "lines count against the strong lines of the 1-start helix; they "
                                                     "alone tell lattices of one pitch apart.", section="Scan"),
    })

TYPES["AmyloidInitialModel"] = dict(
    name="Amyloid initial model from 2D classes",
    blurb="Builds the first 3D map of an amyloid filament from its 2D class averages (Scheres 2020). At the resolution "
          "of class averages the filament is one cross-section turned by the twist along its axis, so each row of a "
          "class average is a projection of that cross-section at the angle its position along the crossover gives. "
          "The cross-section, the position of every class along the crossover and the crossover distance are fitted "
          "together; the map is the cross-section turned by the twist, the start of a helical refinement.",
    needs="A 2D classification of filament segments, best in long boxes that span a good part of a crossover (or a "
          "Select of the classes of one kind of filament).",
    typical="For amyloids (tau, alpha-synuclein, amyloid-beta): rise 4.75 Å, twist about -1°, a crossover of "
            "several hundred Å, where neither ab initio in C1 nor a lattice start can work.",
    inputs={"class2d": I("2D classes", "The 2D classification of the segments (all its classes holding enough "
                                       "particles, or those given in Classes), or a Select of its classes."),
            "particles": I("Segments to refine", "Optional: the extraction of the same picks at the refinement's box. "
                                                 "Refined from this map when Refinement afterwards is on.")},
    fields={
        "rise_a": B("Rise (Å)", "Distance between successive cross-sections along the axis: 4.75 Å for cross-beta "
                                "amyloids."),
        "crossover_a": B("Crossover (Å)", "Distance along the filament over which it turns by 180°, e.g. measured "
                                          "between two narrowest points of a long class average. 0: searched."),
        "twist_deg": F("Twist (°)", "Twist per rise instead of the crossover (negative: left-handed). 0: from the "
                                    "crossover and the hand.", section="Helix"),
        "hand": B("Hand", "The twist's sign, which 2D classes cannot show. Amyloid filaments are left-handed.",
                  choices=[["left", "Left-handed (twist < 0)"], ["right", "Right-handed (twist > 0)"]]),
        "crossover_min_a": F("Search from (Å)", "Shortest crossover tried when it is searched.", section="Helix"),
        "crossover_max_a": F("Search to (Å)", "Longest crossover tried when it is searched.", section="Helix"),
        "crossover_step_a": F("Search step (Å)", "Coarse step of the crossover search; the best is refined in steps "
                                                 "of a fifth of it.", section="Helix"),
        "diameter_a": B("Cross-section diameter (Å)", "The disc the cross-section is reconstructed in. 0: 0.8 x the 2D "
                                                      "classification's tube width, else 3/4 of the box."),
        "res_a": F("Resolution (Å)", "Final resolution of the cross-section. 0: 2.5 x the classes' pixel size, at "
                                     "least 8 Å.", section="Fit"),
        "res_start_a": F("Start resolution (Å)", "The first iterations work at this resolution, moving to the final one "
                                                 "over the first half of the rounds.", section="Fit"),
        "n_iter": F("Iterations", "Rounds of reconstruction and alignment per random start.", section="Fit"),
        "seeds": F("Random starts", "Each class starts at a random place along the crossover; the start whose classes "
                                    "fit best is kept.", section="Fit"),
        "step_deg": F("Angular step (°)", "Sampling of the angle along the crossover.", section="Fit"),
        "tilt_deg": F("In-plane tilt (°)", "Each class may lie tilted within this of the axis.", section="Fit"),
        "shift_a": F("Shift across (Å)", "Each class may be off the axis by up to this.", section="Fit"),
        "reg": F("Regularisation", "Weight of the term that keeps the cross-section small where the classes say "
                                   "little.", section="Fit"),
        "weight": F("Class weights", "How much each class counts in the cross-section.", section="Fit",
                    choices=[["particles", "By its particles"], ["equal", "Equal"]]),
        "seed": F("Random seed", "Seed of the random starts.", section="Fit"),
        "search_seeds": F("Search starts", "Crossover search: random starts for each half of the classes at every "
                                           "crossover, the same at each. Their spread decides when another crossover "
                                           "counts as nearly as good.", section="Helix"),
        "use_classes": B("Classes", "Class numbers of the 2D classification to use (e.g. 3, 7, 12). Empty: a Select's "
                                "classes, else every class with enough particles."),
        "min_particles": F("Fewest particles", "Classes with fewer particles are left out.", section="Classes"),
        "map_box": F("Map box (px)", "Box of the map written. 0: the class averages' length at the map's pixel size, "
                    "rounded to an even box (an odd class box at the same pixel size gains or loses one pixel).", section="Map"),
        "map_apix": F("Map pixel size (Å)", "Pixel size of the map written (e.g. the segments' to be refined). 0: the "
                                            "class averages'.", section="Map"),
        "protofilaments": B("Protofilaments", "How many protofilaments the filament has, as you state it (it is never "
                                              "detected): 1, or 2 related by a near 2-fold screw (tau paired helical "
                                              "filaments, many beta-amyloid and alpha-synuclein pairs). With 2 the "
                                              "refinement afterwards ends with the pseudo-2_1 screw: half the rise, 180° "
                                              "plus half the twist.",
                           choices=[[1, "One"], [2, "Two, a near 2-fold screw"]]),
        "then_refine": B("Refinement afterwards", "Queue the helical refinement of the segments to refine from this map "
                                                  "with the measured rise and twist (then the pseudo-2_1 one with two "
                                                  "protofilaments) and a sharpening of the last. Needs the segments.",
                         choices=[["off", "No"], ["helical", "Yes: helical refinement and Sharpen"]]),
        "gpus": GPUS(multi=False, section="Map"),
    })

MODEL_FIELD = B("Atomic model", "A PDB id (e.g. 6CVM: downloaded from the PDB once, into the project's models folder) or "
                                "a .pdb / .cif file (absolute, or relative to the project; Browse… or Upload…).")
ASSEMBLY_FIELD = F("Biological assembly", "With a PDB id: the biological assembly (1, 2, ...) instead of the deposited "
                                          "model, e.g. the whole oligomer when only one copy was deposited.",
                   section="Model")
CHAINS_FIELD = F("Chains", "Use only these chains of the model (e.g. \"A, B\"). Empty: all.", section="Model")
DROP_CHAINS_FIELD = F("Leave out chains", "Chains of the model the map does not hold (e.g. \"B, C\": a partner absent from "
                      "the sample) are left out. Auto: each chain is measured against the map (its CC, the share of its atoms "
                      "inside the contour, the density at its atoms) and chains without density are left out. The job reports "
                      "the per-chain numbers and the chains it would leave out either way; empty leaves every chain in.",
                      section="Model")

TYPES["FitModel"] = dict(
    name="Fit model into map",
    blurb="Places an atomic model (from the PDB or a file) into a map as a rigid body: every orientation and position "
          "is tried, the best ones refined and both hands of the map compared. A subunit of an oligomer is placed as "
          "many times as it fits (Copies), the copies refined together without clashes. Reports how sure the fit "
          "is, every distinct placement (tick some and place those), then the full map-vs-model report "
          "(correlations, Q-scores, geometry) with the model drawn in the map.",
    needs="A map (any map job, a class, or an .mrc file) and an atomic model: a PDB id or a .pdb / .cif file.",
    typical="To place a published or predicted model in a new map, to check a map's hand, or to start model building.",
    inputs={"map": I("Map", "The map the model is fitted into (for a job with classes, the class). Empty: the .mrc "
                            "file in Map file.")},
    fields={
        "model": MODEL_FIELD,
        "assembly": ASSEMBLY_FIELD,
        "chains": CHAINS_FIELD,
        "drop_chains": DROP_CHAINS_FIELD,
        "cls": B("Class", "For a job with several maps: the class (1-based). 0: the class with most particles."),
        "map_path": B("Map file", "An .mrc file instead of the map input (absolute, or relative to the project)."),
        "resolution_a": B("Map resolution (Å)", "The final fit and the report use the map at this resolution. 0: the "
                                                "map job's resolution."),
        "search": B("Search", "Global: every orientation and position (the model can be anywhere). Local: the model is "
                              "already roughly in place in the map's frame; only refine it.",
                    choices=[["global", "Global (every orientation)"], ["local", "Local (already in place)"]]),
        "copies": B("Copies", "How many copies of the model to place. auto: every distinct placement far above the "
                              "search's noise that does not overlap the others (one chain of an octamer: 8; the whole "
                              "complex: 1). A number places that many (the best non-overlapping ones; more searches "
                              "with the copies found taken out of the map when needed). The copies are refined together "
                              "without clashes and written as one model, chains A, B, ...",
                    choices=[["auto", "auto (as many as fit)"], ["1", "1"], ["2", "2"], ["3", "3"], ["4", "4"],
                             ["6", "6"], ["8", "8"], ["12", "12"], ["24", "24"]], free=True),
        "from_fit": F("Place solutions of", "A finished Fit model job: place the solutions given below from its list "
                                            "(no search), refine them together and report (the page's Fit ticked).",
                      section="Search", job_types=("FitModel",)),
        "solutions": F("Solutions", "The solutions of that job to place, by number (e.g. 1, 3, 4).", section="Search"),
        "search_res_a": F("Search resolution (Å)", "Resolution of the global search. 0: 8 Å, or the map's own "
                                                   "resolution when it is coarser.", section="Search"),
        "angular_step_deg": F("Angular step (°)", "Rotation step of the global search. 0: from the model's size "
                                                  "(6 - 15°). Smaller is slower and rarely needed.", section="Search"),
        "cascade": F("Coarse to fine", "Global search in two stages: every rotation of a twice coarser grid at twice "
                                       "the search resolution, then only the rotations near the best of those at the "
                                       "full step and resolution (every rotation when those cover half of the grid). "
                                       "auto: for a large model (a big domain or more at an 8 Å search), where it "
                                       "is several times faster; on: always; off: every rotation of the full grid.",
                     section="Search",
                     choices=[["auto", "auto (large searches)"], ["on", "on"], ["off", "off (every rotation)"]]),
        "check_hand": F("Check the hand", "Also fit into the mirrored map: tells whether the map has the right hand.",
                        section="Search"),
        "sym": F("Map symmetry", "The map's point group: copies of a subunit are also generated by it, and the "
                                 "confidence compares the best placement with the best one that is not its symmetry "
                                 "mate. auto: the map job's symmetry (and its helical rise and twist).", section="Search",
                 choices=[["auto", "auto (the map job's)"]] + SYM_CHOICES, free=True),
        "region": F("Region", "Place the model inside this mask only (a Create mask job or an .mrc), e.g. one subunit "
                              "of a larger map.", section="Search"),
        "candidates": F("Candidates refined", "Search peaks refined per hand. 0: 16 for one copy, more when "
                                              "several copies are wanted. More helps a small subunit in a big map.",
                        section="Search"),
        "per_chain": F("Refine each chain", "After the whole model, refine every chain as a rigid body of its own "
                                            "(domains or subunits that moved).", section="Refinement"),
        "refine_scale": F("Refine the scale", "Also fit the model's size: reports the map's pixel size when it is off by "
                                              "a few percent.", section="Refinement"),
        "validate": F("Full report", "Map-vs-model report of the fitted model: FSC, correlations, Q-scores, geometry, low-density stretches (listed, nothing removed) and chains possibly outside their density.",
                      section="Report"),
        "q_scores": F("Q-scores", "Report: Q-scores per atom and residue.", section="Report"),
        "morph": B("Morph into the map", "After docking, change the model's shape to fit the density (a model of "
                                         "another state, domains or subunits that moved). Morph and refine: its "
                                         "domains and chains move as rigid bodies, a smooth shift field pulls the rest "
                                         "into the density at low resolution, then Refine model in map's full "
                                         "refinement. Morph only: the first part, quick. The docked model is kept as "
                                         "fitted_rigid.cif.",
                   choices=[["off", "off (rigid fit)"], ["refine", "morph and refine"], ["morph", "morph only"]],
                   accepts=SWITCH_WORDS),             # (jobs made while it was a switch: modelfit.morph_mode)
        "morph_resolution_a": F("Morph resolution (Å)", "The map is blurred to this resolution for the morph. 0: the "
                                                        "larger of 8 Å and twice the map's resolution.", section="Morph"),
        "morph_domains": F("Morph rigid bodies", "auto: the model's structural domains (across chains), then each chain "
                                                 "and the domains of large chains; chains or domains alone; none: the "
                                                 "shift field only.", section="Morph",
                           choices=[["auto", "auto"], ["chains", "chains"], ["domains", "domains"], ["none", "none"]]),
        "morph_half": F("Morph against", "auto: half map 1 when the map job has half maps, so that half map 2 measures "
                        "overfitting (CC_mask, Q and FSC work vs free in the summary and the report); else the full map. "
                        "1 or 2: that half map; full: the full map (not cross-validated). The rigid docking always uses the "
                        "full map.", section="Morph",
                        choices=[["auto", "auto (half map 1 when there are halves)"], ["1", "half map 1"],
                                 ["2", "half map 2"], ["full", "the full map"]]),
        "morph_final_full": F("Then refit the full map", "After the cross-validated morph, morph (and refine) the docked "
                              "model again against the full map and write that model; the work / free numbers stay "
                              "those of the half fit. On by default: the half fit alone is less accurate (half the signal).", section="Morph"),
        "truncate": F("Truncate side chains", "After the fit (and morph): cb removes every side chain past CB; ca keeps the "
                      "CA atoms alone, a CA trace for maps of 8 Å and coarser. The whole model is kept as "
                      "fitted_untruncated.cif.", section="Morph",
                      choices=[["off", "off"], ["cb", "to CB"], ["ca", "CA trace"]]),
        "truncate_res_a": F("Truncate where coarser than (Å)", "Truncate only the residues whose local resolution (the map "
                            "job's local-resolution map) is coarser than this. 0: every residue.", section="Morph"),
    })

TYPES["ModelFromSequence"] = dict(
    name="Model from sequence",
    blurb="Builds an atomic model by placing predicted protein domains in a map, joining them into chains and "
          "refining their fit. Choose a map and the sample's sequences, or supply a FASTA file. Unplaced "
          "fragments are reported for inspection.",
    needs="A map (any map job, a class, or an .mrc file) and the sequences: the sample's components (Project > "
          "Sample: Add FASTA, then Find structures for each) or a FASTA text in the form.",
    typical="To start a model of a complex at 3 - 6 Å from its sequences, where predicted domains are good but their "
            "arrangement is not known.",
    inputs={"map": I("Map", "The map the model is built into (for a job with classes, the class). Empty: the .mrc file "
                            "in Map file.")},
    fields={
        "source": B("Source of the structures", "Predicted / deposited models (default): structures from the AlphaFold DB "
                    "or the PDB, cut into domains and docked into the map. Structor (map tracing): the chains are "
                    "traced in the map by Structor's networks and these sequences threaded onto them, then refined; "
                    "the structure, fragment, placement and morph settings are not used.",
                    choices=[["predicted", "predicted / deposited models (AlphaFold DB / PDB, docked)"],
                             ["structor", "Structor (map tracing)"]]),
        "components": B("Components", "The sample's components to build, by name (comma-separated). Empty: every "
                                      "protein component with a sequence."),
        "fasta": dict(B("FASTA sequence or file", "Paste FASTA entries or enter a file path instead of the sample's "
                        "components. One component per entry; use copies=N in its header for multiple copies. "
                        "Empty: use the selected sample components."), multiline=True),
        "structures": F("Structures", "A structure for a component over the sample's choice: name=AF-P00722-F1; "
                                      "other=PDB 1ABC.H; third=models/mine.cif (an AlphaFold DB id, a deposited chain "
                                      "or a model file; a PAE file beside it as <name>_pae.json is read too).",
                        section="Sequences"),
        "find": F("Find missing structures", "Components without a chosen structure: look one up when the job starts "
                                             "(the AlphaFold DB by sequence, the RCSB sequence search; a network call) "
                                             "and take the best hit.", section="Sequences"),
        "email": F("E-mail for EBI BLAST", "Your address: the whole AlphaFold DB is also searched by BLAST at the "
                                           "EMBL-EBI (its terms of use ask for one). Empty: no BLAST search.",
                   section="Sequences"),
        "cls": B("Class", "For a job with several maps: the class (1-based). 0: the class with most particles."),
        "map_path": B("Map file", "An .mrc file instead of the map input (absolute, or relative to the project)."),
        "resolution_a": B("Map resolution (Å)", "The fits and the report use the map at this resolution. 0: the map "
                                                "job's resolution."),
        "plddt_min": F("Lowest pLDDT", "Residues of a prediction below this confidence are left out (disordered "
                                       "termini, loops). 70: AlphaFold's 'confident'.", section="Fragments"),
        "pae_cutoff": F("PAE cutoff (Å)", "Residues whose predicted aligned error is below this are linked when the "
                                          "prediction is cut into rigid domains.", section="Fragments"),
        "min_residues": F("Smallest fragment", "Domains with fewer residues are left out (listed in the table).",
                          section="Fragments"),
        # (on the benchmarks assign places fewer fragments, not more correct ones)
        "order": B("Placement order", "Joint (default): the best placement of any fragment first, the rest scored "
                                      "again in the map without it, then domains linked along the sequence, small or "
                                      "missing ones searched next to their placed neighbours and all refined together. "
                                      "Assign (EXPERIMENTAL): every candidate also scored by whether the side-chain "
                                      "density follows the fragment's sequence, one set chosen for all fragments "
                                      "together (no overlaps, sequence neighbours within reach), then as joint; it "
                                      "does not place more fragments correctly than joint. Best first: joint without "
                                      "the linking step. Largest first: a fixed order, for comparison.",
                   choices=[["joint", "joint (best first, linked, refined together)"],
                            ["assign", "assign - EXPERIMENTAL (registration, chosen together)"],
                            ["pursuit", "best first"], ["sequential", "largest first"]]),
        "z_min": F("Accept at z", "A placement is accepted at this many standard deviations above the search's noise ...",
                   section="Placement"),
        "gap_min": F("... and a gap of", "... and this many above the fragment's best other placement (copies aside).",
                     section="Placement"),
        "z_link": F("Accept next to a neighbour at z", "Joint: the z a fragment needs where its placed sequence "
                                                       "neighbour lets it lie.", section="Placement"),
        "search_res_a": F("Search resolution (Å)", "Resolution of the searches. 0: 1.5 x the map's, between 5 and 8 Å.",
                          section="Placement"),
        "check_hand": F("Check the hand", "Also search the mirrored map (the largest fragments decide the hand).",
                        section="Placement"),
        "region": F("Region", "Place fragments inside this mask only (a Create mask job or an .mrc).", section="Placement"),
        "morph": B("Morph into the map", "After placing: rigid bodies and a smooth shift field pull the model into the "
                                         "density, its geometry relaxed. The placed domains are kept as fitted_rigid.cif.",
                   choices=[["morph", "morph"], ["off", "off (placed domains as they are)"]]),
        "morph_resolution_a": F("Morph resolution (Å)", "The map is blurred to this resolution for the morph. 0: the "
                                                        "larger of 8 Å and twice the map's resolution.", section="Morph"),
        "refine": B("Then refine", "Queue a Refine model in map job on the assembled model."),
        "validate": F("Full report", "Map-vs-model report of the model: FSC, correlations, Q-scores, geometry, low-density stretches (listed, nothing removed) and chains possibly outside their density.",
                      section="Report"),
        "q_scores": F("Q-scores", "Report: Q-scores per atom and residue.", section="Report"),
    })

STRUCTOR_NAME = "Structor: build model from map"      # the user-facing name (structor.NAME is the short one)

TYPES["Structor"] = dict(
    name=STRUCTOR_NAME,
    blurb="Builds an atomic model from the map alone: networks find the C-alpha positions and link them into chains, "
          "the sample's sequences are threaded onto the chains (or none: sequence-free), the backbone and side chains "
          "are built and the model is refined. The C-alpha trace, the model before refinement and the refined model "
          "are kept as separate models. Experimental: a built model must be checked residue by residue.",
    needs="A map at about 4 Å or better (any map job, a class, or an .mrc file), its half maps for the side-chain test; "
          "for threading, the sample's protein sequences (Project > Sample: Add FASTA).",
    typical="A first model of a new map where no predicted or deposited structure fits, or to compare a traced model with "
            "a docked one. In sequence-free mode the residue names are the network's guesses.",
    inputs={"map": I("Map", "The map the model is built in (for a job with classes, the class). Empty: the .mrc file in "
                            "Map file."),
            "start": I("Start model", "Optional: a docked or built model to complete - Model from sequence's placed "
                                      "predicted domains, a Fit model into map job, a model saved from the model editor, "
                                      "or any job holding a model in this map. Its residues are kept where the map "
                                      "supports them and Structor builds only what it leaves out, continuing its chains "
                                      "in the sequence. Empty: Structor builds the whole model from the map.")},
    fields={
        "sequences": B("Sequences", "Sample: thread the sample's protein sequences onto the traced chains (residues "
                       "named and numbered by the sequence). None: sequence-free (no sequence is used; residue names "
                       "are the network's guesses or ALA).",
                       choices=[["sample", "the sample's sequences"], ["none", "none (sequence-free)"]]),
        "components": B("Components", "The sample's components to thread, by name (comma-separated). Empty: every "
                                      "protein component with a sequence."),
        "symmetry": B("Symmetry", "The point group that relates the copies of each component (RELION's frames about "
                      "the box centre: Cn about z, the D 2-fold about x). Structor uses the symmetry to assign fragments "
                      "to copies and transfer sequence labels between them. Each copy is built from its own trace. "
                      "Sample uses the point group stated in Project > Sample, or C1 when none is stated. "
                      "Sample skips the point group for a helical sample. Choose a point group explicitly to use "
                      "that group, including for a helical sample. Click the symmetry chip to pin the sample's current group. "
                      "Structor applies a point group only when the user states it. It uses the group "
                      "for a component whose number of copies in the sample is a multiple of the group's order, "
                      "and only where the traced chains and the map hold the group. Otherwise the copies are made "
                      "without symmetry and the job "
                      "says why.", choices=[["sample", "the sample's (none when not stated)"]] + SYM_CHOICES,
                      free=True),
        "seqfree_types": F("Sequence-free residue names", "Predicted: the network's most likely residue type, marked "
                           "as a guess in the per-residue table. ALA: every residue alanine (poly-Ala).",
                           choices=[["predicted", "predicted (guesses)"], ["ala", "poly-Ala"]], section="Sequences"),
        "unplaced": F("Chains placed in no sequence", "With sequences, what happens to traced chains the sequences could not be "
                      "placed on (poly-Ala). keep: every traced chain is built. composition: the model keeps those nearest "
                      "the placed chains while it holds no more residues than the sample's components (length times copies), "
                      "so density of other molecules in the box is left out; state every copy the map holds, or correct chains may be left "
                      "out too. drop: only residues placed in a sequence. Chains "
                      "left out are written with the pruned candidates.",
                      choices=[["keep", "keep all"], ["composition", "up to the sample's composition"],
                               ["drop", "only placed residues"]], section="Sequences"),
        "mpnn": F("Residue-type profile", "Add the residue-type profile of each traced chain from Celeris' own C-alpha "
                  "network to the map's evidence when threading the sequences and when naming residues "
                  "sequence-free. The network's weights are not part of this version, so the setting is hidden "
                  "and the job uses the map's evidence alone.", section="Sequences"),
        "nucleic": F("Nucleic acid", "Experimental. Also build RNA and DNA: phosphorus atoms found by the same "
                     "network, traced into strands, nucleotides placed in the density and refined together with the "
                     "protein. Works where the local resolution is better than about 3.3 Å; the base types are mostly "
                     "guesses (purine / pyrimidine right on about 6 of 10, the exact base on about 3 of 10), and "
                     "placing a strand on the sample's RNA / DNA sequence is rare (long, clean strands only). The "
                     "refinement can move phosphorus atoms out of their density.",
                     # (a 70S ribosome map, EMD-42495: 0.87 of the deposited phosphorus atoms built within 1.5 Å
                     # before the refinement, 0.59 after it)
                     section="Sequences"),
        "cls": B("Class", "For a job with several maps: the class (1-based). 0: the class with most particles."),
        "map_path": B("Map file", "An .mrc file instead of the map input (absolute, or relative to the project)."),
        "resolution_a": B("Map resolution (Å)", "The refinement and the report use the map at this resolution. 0: the "
                                                "map job's resolution."),
        "refine": F("Refine", "Refine the built model in the map (most of the job's time). Off: the backbone as built "
                    "through the C-alphas.", section="Refinement"),
        "side_chains": F("Side chains", "Build side chains where the density supports them (a test on the half "
                         "maps), between two refinements.", section="Refinement"),
        "finalize": F("Finalize the model", "Instead of that test: every residue named by the atoms it has (the sequence's "
                      "type, else the map's: each type placed on the backbone and its density fit compared) and every "
                      "side chain of that type built and fitted where the local resolution is finer than 5 Å. What cannot "
                      "be built is named ALA (CB present) or UNK, or keeps the sequence's name with a stated reason.",
                      section="Refinement"),
        "glycans": F("Glycans", "N-glycans on N-X-S/T asparagines after the refinement: each sugar fitted in one half "
                     "map and kept only where the other half map supports it. Auto: when the sample's sequences were "
                     "threaded. On 11 public maps (2.0 - 3.3 Å) 86 % of the built sugars were within 1 Å of a "
                     "deposited one and 41 % of the N-linked sugars came back.",
                     choices=[["auto", "auto (with sequences)"], ["on", "on"], ["off", "off"]], section="Refinement"),
        "waters": F("Waters", "Waters at map peaks 2.4 - 3.4 Å from a nitrogen or oxygen, seen in both half maps. Off "
                    "by default: on the same 11 maps 41 % of the placed waters were within 1 Å of a deposited one. "
                    "Auto: at 3.0 Å or finer.",
                    choices=[["off", "off"], ["auto", "auto (3.0 Å or finer)"], ["on", "on"]], section="Refinement"),
        "iters": F("Iterations per level", "L-BFGS iterations per blur level of each refinement.", section="Refinement"),
        "validate": F("Full report", "Map-vs-model report of the refined model: FSC, correlations, Q-scores, geometry.",
                      section="Report"),
        "q_scores": F("Q-scores", "Report: Q-scores per atom and residue.", section="Report"),
        "weights": F("Weight file", "Another Structor weight file (.pt). Empty: the installed one (downloaded on first "
                     "use).", section="Networks"),
        "hand": F("Hand", "Auto: the map's hand from the traced helices (alpha helices of L-amino acids are "
                  "right-handed); a map with left-handed helices is built in its mirror image, written beside the "
                  "model as map_fitted_into.mrc, and the job says so. With too few helices the mirror image is searched "
                  "too. Given: build in the map as it is. Mirrored: build in its mirror image.",
                  choices=[["auto", "auto (from the helices)"], ["given", "the map as it is"],
                           ["mirrored", "its mirror image"]], section="Networks"),
        "mask": B("Mask", "Optional: only build inside this mask. C-alpha (and phosphorus) positions the network finds "
                          "outside it, grown by the margin below, are dropped before the chains are traced, and parts "
                          "of the map outside it are not searched. The network still reads the map as it is, and the "
                          "refinement and the report use the whole map. A Create mask job, a job with a mask (a "
                          "refinement's, Sharpen's) or an .mrc file; it is resampled to the map's grid. Empty: the "
                          "whole map.", choices=[["", "None (the whole map)"]], free=True, job_types=MASK_JOBS),
        "mask_margin_a": F("Mask margin (Å)", "With a mask: positions within this distance of the mask are kept, so a "
                                             "tight mask does not cut C-alphas at the protein's surface.",
                           section="Networks"),
        "start_file": F("Start model file (experimental)", "A model file (.cif or .pdb, gzipped too, placed in this map) to "
                        "complete instead of the Start model input: an uploaded or saved model. It is refused when its "
                        "backbone reads no density in the map; a chain of it that reads none (a copy placed off the "
                        "map) is left out. Empty: the Start model input, or none.",
                        section="Start model"),
        "start_trim": F("Replace poorly fitting start residues (experimental)", "With a start model: its residues whose backbone "
                        "reads the map below this share of the model's median (averaged over three residues) give way "
                        "to the traced residues, so a misplaced loop is not kept; where the trace has nothing in "
                        "their place they are put back. 0: keep every residue.",
                        section="Start model", bounds=(0.0, 1.0)),
        "start_fill": F("Close short gaps (experimental)", "With a start model and sequences: after the new chains are joined to "
                        "the start model, a gap of up to 4 missing residues between two pieces of a chain is closed "
                        "by a path of C-alphas through the unbuilt density between them, where both ends read density "
                        "and lie close enough for the missing residues to span them. Longer gaps and chain ends are "
                        "left as the trace built them.",
                        section="Start model"),
        "start_hold": F("Hold start residues (experimental)", "With a start model: how strongly its residues keep their shape in the "
                        "first refinement (restraints between neighbouring atoms of the start model); the second "
                        "refinement, after the side chains, holds them at a tenth of this so that the final model "
                        "fits the map. 0: refined like the new residues.", section="Start model",
                        bounds=(0.0, 100.0)),
    })

TYPES["RefineModel"] = dict(
    name="Refine model in map",
    blurb="Refines an atomic model against a map on the GPU, keeping its chemistry: protein, nucleic acid and glycan restraints with "
          "their links, Ramachandran and rotamer terms, contacts with riding hydrogens. A first pass in about a minute before your "
          "own Phenix run, or instead of it where the comparison in the guide says it is near enough; then the full map-vs-model report.",
    needs="A map (any map job, a class, or an .mrc file) and an atomic model in the map's frame: a Fit model into map job, a PDB id "
          "or a .pdb / .cif file.",
    typical="After Fit model into map, or to improve a predicted or rough model before phenix.real_space_refine.",
    inputs={"map": I("Map", "The map the model is refined against (for a job with classes, the class). Empty: the .mrc file in "
                            "Map file."),
            "model_job": I("Fitted model", "A job holding the model (Fit model into map, or an earlier refinement), instead of the "
                                           "Atomic model setting."),
            "ligand_job": I("Ligand restraints", "Ligand restraints jobs: their dictionaries restrain the model's ligands of "
                                                 "the same code, in place of the library's entry of that code.")},
    fields={
        "model": MODEL_FIELD,
        "assembly": ASSEMBLY_FIELD,
        "chains": CHAINS_FIELD,
        "drop_chains": DROP_CHAINS_FIELD,
        "conformer": F("Alternate conformer", "For a model with alternate conformers. A label (for example A or B) refines "
                       "that conformer plus the shared atoms and writes only those. auto, or empty: each residue's "
                       "highest-occupancy conformer is refined and the others are written back with their residues, "
                       "moved with its backbone.", section="Model"),
        "cls": B("Class", "For a job with several maps: the class (1-based). 0: the class with most particles."),
        "map_path": B("Map file", "An .mrc file instead of the map input (absolute, or relative to the project)."),
        "resolution_a": B("Map resolution (Å)", "The map's resolution. 0: the map job's resolution."),
        "use_half": F("Refine against half map", "1 or 2: refine against that half map only, so the other one measures overfitting "
                                                 "(FSC work minus free in the report). 0: the full map.", section="Refinement"),
        "disulfides": F("Disulfide bonds", "Which cysteine pairs are bonded. Auto: the model's records (mmCIF struct_conn "
                                           "or PDB SSBOND) and pairs whose sulfur atoms lie within 3 Å. Keep: the records "
                                           "only. Off: none. The refined model is written with the bonded pairs.",
                        choices=[["auto", "Auto (records + close pairs)"], ["keep", "The model's records only"],
                                 ["off", "None"]], section="Model"),
        "rotamers": F("Rotamer search", "Shortlist library poses, relax them in a fixed shell and compare with the current "
                                        "conformation using the refinement energy and density support.", section="Refinement"),
        "adp": F("Refine B factors", "B factors after the coordinates: one per residue (between 5 Å² and the largest B, smoothed "
                                     "over covalent links), each atom's allowed to differ from it as B per atom sets.",
                 section="Refinement"),
        "peptide_flips": F("Peptide flips", "At the last blur level, each peptide next to a residue outside the Ramachandran-"
                                            "favoured region is also tried turned by 180° about its two C-alphas; both are "
                                            "relaxed, and the turn is kept when it lowers the refinement energy and raises "
                                            "the two residues' density. Not run on maps coarser than 4 Å.", section="Refinement"),
        "cdl": F("Conformation-dependent backbone", "Backbone angle and bond targets that follow each residue's phi / psi "
                                                   "(the conformation-dependent library, Berkholz et al. 2009) instead of one "
                                                   "fixed value per angle.", section="Refinement"),
        "b_max": F("Largest B (Å²)", "The B factors' upper bound. Residues near it are counted on the page: a weak or "
                                     "misplaced part at a large B adds little to CC_mask.", section="Refinement"),
        "adp_atom": F("B per atom", "How much each atom's B may differ from its residue's: the weight of the penalty on the "
                                    "atoms' deviations in log B (0: one B per residue; larger values keep the atoms closer "
                                    "to their residue's B).", section="Refinement"),
        "adp_neighbour": F("B: neighbour pull", "Weight of the pull that bonded and nearby atoms' B exert on each other "
                                                "(main chain with main chain, side chain with side chain, weighted by "
                                                "distance; with the B per atom only, 0: off).",
                           section="Refinement"),
        "adp_group": F("B: residues per group", "Consecutive residues of a chain that share one B, each residue deviating a "
                                                "little from its group's (for maps at low resolution). 0: off.", section="Refinement"),
        "adp_group_pen": F("B: group deviation penalty", "Weight of the penalty on a residue's deviation from its group's B.",
                           section="Refinement"),
        "adp_slope": F("B per atom: resolution slope", "The B-per-atom penalty is multiplied by (resolution / 3 Å) to this "
                                                       "power, so it grows at lower resolution. 0: the same at every resolution.",
                       section="Refinement"),
        "adp_dev_fold": F("B per atom: largest factor", "The largest factor between an atom's B and its residue's (above 1, e.g. 1.5). 0: none.",
                          section="Refinement"),
        "adp_shells": F("B fit: shell weights", "How the B fit weighs the map's resolution shells. flat: as they come (the strong "
                                                "low-resolution shells dominate); whiten: every shell up to the resolution alike; fsc: "
                                                "whiten, times how well the starting model agrees with the map in each shell.",
                        section="Refinement", choices=(("flat", "flat"), ("whiten", "whiten"), ("fsc", "fsc"))),
        "final_blur": F("Last level's blur", "The last blur level's Gaussian, as a fraction of the resolution (earlier "
                                             "levels 0.225).", section="Refinement"),
        "rama_weight": F("Ramachandran weight", "The weight of the Ramachandran term against the other geometry terms. A larger "
                                                "value keeps backbone angles in the allowed regions more firmly (0: none); a value "
                                                "well above the default makes the backbone more regular than real structures are.", section="Refinement"),
        "rotamer_outlier_weight": F("Rotamer outlier weight", "The weight of a term that pulls side chains in rotamer outliers "
                                    "to the nearest allowed conformation (0: none). It lowers the count of rotamer outliers "
                                    "at a small cost in map fit.", section="Refinement"),
        "restraint_sigma_scale": F("Restraint width", "The standard deviations of Celeris's own restraint entries as a multiple "
                                   "of the spread measured in high-resolution structures (1.0). Jobs made before this "
                                   "setting refined at 1.5 and keep it.", section="Refinement"),
        "morph": B("Pull displaced parts into density", "Before the refinement, move parts of the model that sit outside their "
                   "density (a model of another state, a domain or subunit turned): rigid bodies (the model's domains, chains) "
                   "first, then a smooth shift field, at a low resolution where the refinement alone cannot reach that far. "
                   "auto: only when a first pass finds displaced parts; on: always; off: refinement only.",
                   choices=(("auto", "auto"), ("on", "on"), ("off", "off")),
                   accepts=("", "true", "false", "yes", "no", "0", "1")),   # (modelrefine: a former switch's words)
        "morph_resolution_a": F("Morph resolution (Å)", "The map is blurred to this resolution for the morph. 0: the larger of "
                                                        "8 Å and twice the map's resolution.", section="Morph"),
        "morph_domains": F("Morph rigid bodies", "auto: the model's structural domains (across chains: a subunit moves as one), "
                                                 "then each chain and the domains of large chains; chains or domains alone; none: "
                                                 "the shift field only.", section="Morph",
                           choices=(("auto", "auto"), ("chains", "chains"), ("domains", "domains"), ("none", "none"))),
        "global_fit": F("Global fit first", "For a model of another state: before the morph, the model's domains are moved as "
                                            "rigid bodies towards the map's density by optimal transport between the two "
                                            "(several starts), and the model as given is refined as well; the refined model "
                                            "fitting the map better is kept. About three times the run time.", section="Morph",
                        choices=(("off", "off"), ("on", "on"))),
        "global_starts": F("Global fit starts", "The model as given and random turns and shifts of its domains, each moved "
                                                "by the global fit; the best fit to the map is taken.", section="Morph"),
        "ncs": F("Restrain copies (NCS)", "Copies of a chain (found by sequence and structure) are held close to each "
                                           "other: each copy is fitted onto the group's reference by the best rigid operator "
                                           "(refitted during the refinement) and its atoms are pulled toward the group's mean. "
                                           "Where a copy differs by more than the cutoff the restraint stops growing and the "
                                           "map decides. auto: the chains found to be copies; stated: only the groups below; "
                                           "off.", section="Symmetry",
                 choices=(("off", "off"), ("auto", "auto"), ("stated", "stated"))),
        "ncs_groups": F("Copies you state", "Groups split by ; and chains by , (A,B,C; D,E). A residue range limits a chain: "
                                            "A:10-80,B:10-80. With auto, the chains named here are grouped as stated and the "
                                            "others are found.", section="Symmetry"),
        "ncs_sigma_a": F("NCS spread (Å)", "How far copies are expected to lie from their group's mean where the map agrees.",
                         section="Symmetry"),
        "ncs_cutoff_a": F("NCS cutoff (Å)", "Beyond this deviation an atom's NCS restraint stops growing, so that a loop or "
                                            "rotamer that really differs is left to the map.", section="Symmetry"),
        "symmetry": F("Strict symmetry", "The map's symmetry, as you state it: the copies of a group are generated from its "
                                         "reference copy by the operators of this point group (C3, D2, ...; about the map's "
                                         "centre) and the helical screw below, so they are identical by construction; the "
                                         "contacts of the whole assembly stay in the energy. map: the symmetry and the helical "
                                         "rise and twist of the map's own job. C1 with a rise and twist: a helix alone. Never "
                                         "guessed from the map. off.", section="Symmetry"),
        "helical_rise_a": F("Helical rise (Å)", "Strict symmetry: the rise per subunit along the axis (4.7 - 4.9 Å for a "
                                                "cross-beta fibril). 0: none.", section="Symmetry"),
        "helical_twist_deg": F("Helical twist (°)", "Strict symmetry: the twist per subunit, as the map's refinement reports it.",
                               section="Symmetry"),
        "symmetry_tol_a": F("Symmetry tolerance (Å)", "A copy is tied only if a stated operator reproduces it within this "
                                                      "C-alpha rms; the others stay free and are named in the summary.",
                            section="Symmetry"),
        "symmetry_fit": F("Fit the symmetry from the model", "Before refining, fit the screw (rise, twist, axis) or the point group's "
                                                           "operators to the model's own copies and tie them with the fitted values; the "
                                                           "stated values are the start, and the summary names both. Refused when the "
                                                           "copies do not follow one symmetry.", section="Symmetry"),
        "prior": F("Prediction as a prior", "A structure prediction as a prior: its domains (from the PAE, else its structure) "
                                            "are moved as rigid bodies against the map, then C-alpha distances are restrained "
                                            "to the predicted ones, weighted by the PAE and the pLDDT (none under 50: "
                                            "low-confidence loops stay free), strong at the coarse blur levels and weaker at "
                                            "the map's resolution. auto: when the model is recognised as a prediction; "
                                            "prediction: the model's B column holds pLDDT; rigid: the domain stage alone; off.",
                   section="Prior", choices=(("off", "off"), ("auto", "auto"), ("prediction", "prediction"),
                                             ("rigid", "rigid"))),
        "prior_pae": F("Prediction's PAE file", "The prediction's predicted aligned error: a JSON (AlphaFold DB, AlphaFold, "
                                                "ColabFold, AlphaFold 3) or .npz (Boltz) file for the whole model, or one per "
                                                "chain (A=a.json, B=b.json). Empty: the file the predictor wrote beside the "
                                                "model, else the pLDDT alone sets the pairs' errors (within domains).",
                       section="Prior"),
        "prior_weight": F("Prior strength", "The prior restraints' strength (x the default).", section="Prior"),
        "ligand_restraints": F("Ligand restraint files", "Restraint dictionaries (monomer-library mmCIF from AceDRG, eLBOW, "
                                                         "Grade or Exemplar's RDKit ones; project files, comma-separated) for "
                                                         "ligands the restraint library lacks or that replace its entry of that "
                                                         "code; copied into the job's folder. The dictionaries of the Ligand "
                                                         "restraints jobs given as input and of the job it starts from are used too. Empty: none (a ligand the library lacks takes "
                                                         "the ideal geometry of its PDB CCD entry, or its own input geometry when that entry cannot be read or its atom names do not match).", section="Model"),
        "map_weight": F("Map weight", "The weight of the map against the geometry. 0: whole-model trials at each blur level take "
                                      "the best map fit meeting geometry limits, with a check after the longer refinement.", section="Refinement"),
        "target_bonds_a": F("Target rms bonds (Å)", "The trials' limit on the rms bond deviation.", section="Refinement"),
        "target_angles_deg": F("Target rms angles (°)", "The trials' limit on the rms angle deviation.", section="Refinement"),
        "validate": F("Full report", "Map-vs-model report of the refined model: FSC, correlations, Q-scores, geometry, low-density stretches (listed, nothing removed) and chains possibly outside their density.", section="Report"),
        "q_scores": F("Q-scores", "Report: Q-scores per atom and residue.", section="Report"),
        "edits": F("Edited model file", "Set by Save… on a refined model's Edit tab: this model file (the edits of the Fitted model "
                                        "job) is written and scored as this job's model, not refined again. Empty: a refinement.",
                   section="Report"),
        "score_only": F("Score only", "The model as given is written and scored in the map as this job's model, not refined. "
                                      "Exemplar's start from the New job list makes such a job, which the editor then opens.",
                        section="Report"),
        "all_atom": F("All-atom contacts", "Report: MolProbity's all-atom contacts (hydrogens placed as Reduce places them, the "
                                           "clashscore). Off: no clashscore - heavy-atom contacts under that name -, which is quicker "
                                           "(10 of the report's 13 s for 37,000 atoms); Exemplar's start leaves it off and "
                                           "a job saved from the editor has it.", section="Report"),
        "build_side_chains": B("Build missing side chains", "After the refinement, residues cut short at CB or CA (low-resolution "
                               "depositions, morphs) get their whole side chain where the density supports it: built from the "
                               "library's geometry, the best rotamer chosen in the map, refined in its zone, then tested on the "
                               "half map it was not built against (side-chain Q-score against the Q expected at the local "
                               "resolution, density along the side chain against the backbone and the noise). Residues that fail "
                               "stay truncated. The page lists each residue (side_chains.csv)."),
        "side_chain_max_res_a": F("Build where finer than (Å)", "No side chain is built where the local resolution (the map "
                                  "job's local-resolution map) is coarser than this: there blurred density reads like a "
                                  "side chain's. 0: no limit.", section="Side chains"),
        "side_chain_sequence": F("Sequence for UNK residues", "A sequence (FASTA; a header such as >A or >chains A, B names the "
                                 "chains) that says what UNK residues and poly-Ala runs are, by residue number. Empty: the "
                                 "sample's sequences (Project > Sample); without any, such residues are left as they are.",
                                 section="Side chains"),
        "finalize": B("Finalize the model", "After the refinement, make the model consistent and complete: a residue whose "
                      "atoms do not match its name (a proline without its ring, a Lys cut at CB) takes its type from the "
                      "sequence, or without one from the map (every type placed on the residue's backbone by the rotamer "
                      "search, the density fit of each compared; the table gives the call, the runner-up and their "
                      "difference); every side chain of that type is built and fitted to the map where the local "
                      "resolution is finer than 'Build where finer than', with no acceptance test; what cannot be built "
                      "is named by the atoms present (ALA with a CB, UNK without), or keeps the sequence's name with a "
                      "stated reason. OXT and atom order are set. The report counts rebuilt and renamed residues and "
                      "checks the result (finalize.csv)."),
        "truncate": B("Truncate side chains", "After refining (and building): cb removes every side chain past CB; ca keeps "
                      "the CA atoms alone, a CA trace for maps of 8 Å and coarser. The whole model is kept as "
                      "fitted_untruncated.cif. off: as refined.",
                      choices=(("off", "off"), ("cb", "to CB"), ("ca", "CA trace"))),
        "truncate_res_a": F("Truncate where coarser than (Å)", "Truncate only the residues whose local resolution (the map "
                            "job's local-resolution map) is coarser than this, e.g. 6 for a map of 3.5 - 9 Å. 0: every residue.",
                            section="Side chains"),
    })

TYPES["ModelValidate"] = dict(
    name="Map vs model validation",
    blurb="Compares an atomic model with a map: map-vs-model FSC, FSC against each half map (work / free: "
          "overfitting), correlations (CC_mask, CC_volume, CC_peaks, per chain and residue), Q-scores, atoms inside the "
          "contour, B-factors vs local resolution, and the model's own geometry (Ramachandran, bonds and angles, "
          "clashes, cis peptides, gaps). Lists low-density stretches (nothing removed) and flags chains a quarter of "
          "which lies outside density. Can show the report next to an earlier model's.",
    needs="A job with a map (half maps for work / free) and an atomic model in the map's frame (a PDB id, a file, or a "
          "fitted model).",
    typical="After model building or refinement (Phenix, Coot, ISOLDE), before deposition; with Compare with, to see "
            "what a round of refinement changed.",
    inputs={"map": I("Map", "The refinement (or other map job) the model is compared with."),
            "model_job": I("Fitted model", "A job holding the model (Fit model into map, Model from sequence, "
                                           "Structor, Refine model in map, Import map), instead of the Atomic model "
                                           "setting."),
            "compare": I("Compare with", "An earlier validation or fit of a model of the same structure: both reports "
                                         "side by side, and per residue what changed.")},
    fields={
        "model": MODEL_FIELD,
        "assembly": ASSEMBLY_FIELD,
        "cls": B("Class", "For a job with several maps: the class (1-based). 0: the class with most particles."),
        "use_sharpened": B("Use the sharpened map", "Compare with the job's sharpened map instead of the unsharpened "
                                                    "one (the FSC does not change, the Q-scores do)."),
        "resolution_a": F("Map resolution (Å)", "Correlations are computed with the model map at this resolution. 0: "
                                                "the map job's resolution, else the half maps' corrected FSC 0.143 in the "
                                                "model mask; without either nothing is graded.", section="Validation"),
        "contour": F("Contour level", "Map level for atom inclusion (share of atoms inside the surface). 0: the EMDB's "
                                      "recommended level for an imported EMDB map, else the level enclosing the "
                                      "model's volume.", section="Validation"),
        "work_half": F("Work half", "The half map the model was refined against alone (1 or 2); the other is the free "
                                    "half. 0: a RefineModel input's half (on the half maps it refined against), else not tested - a model refined against "
                                    "the full map fits the noise of both halves alike.",
                       section="Validation"),
        "mask_radius_a": F("Model mask radius (Å)", "The FSC is computed within this distance of the atoms (soft edge "
                                                     "beyond).", section="Validation"),
        "q_scores": F("Q-scores", "Per atom and residue: how well the density around each atom looks like an atom "
                                  "(residues.csv, figure).", section="Validation"),
        "q_interp": F("Q-score sampling", "linear: trilinear, as MapQ (numbers comparable with published Q-scores); "
                                          "cubic: tricubic, steadier per atom under sub-voxel shifts, ~0.02 higher.",
                      section="Validation", choices=(("linear", "linear (MapQ)"), ("cubic", "cubic"))),
        "geometry": F("Model geometry", "Ramachandran, bond lengths and angles, clashes, cis peptides, missing atoms "
                                        "and residues.", section="Validation"),
        "origin_a": F("Map origin (Å)", "x, y, z of the map's first voxel if the model is not in the map's frame from "
                                        "0. Empty: the map file's origin.", section="Frame"),
        "sequence_components": F("Sequence check against", "The sample's components (Project > Sample) whose sequences "
                                 "the model's chains are compared with, names separated by commas. Empty: every "
                                 "component with a sequence, each chain against the one it matches best.",
                                 section="Validation"),
    })

TYPES["ModelMorph"] = dict(
    name="Model along a motion",
    blurb="Fits your atomic model into each frame of a motion - a path drawn in the volume explorer, a series along a "
          "mode, or bins along it - each frame starting from its neighbour's fit, held together by geometry restraints "
          "and an elastic network. Gives a multi-model file and a ChimeraX script that plays it with the maps, the "
          "displacement of every residue, the rigid bodies and hinges of the motion, and how well each frame fits.",
    needs="A Variability maps & clusters job (path, series or bins) or a Modes3D job, and an atomic model: best a Fit "
          "model / Refine model job that placed it in the consensus map; a PDB id or a file that is not placed in the "
          "frames is docked into the frame nearest the mean automatically (both hands) before any frame is fitted.",
    typical="After a path or series along a reproducible mode, to read the motion in residues.",
    inputs={"frames": I("Motion", "The frames: a path or series (Variability maps & clusters), bins along a mode, or a "
                                  "Modes3D job (a series along the chosen mode is made)."),
            "model_job": I("Fitted model", "A Fit model / Refine model job whose model (placed in the consensus map; a "
                                           "fit into the mirrored map mirrors the frames too) is used instead of the "
                                           "Atomic model setting. Its placement is checked in the frame nearest the "
                                           "mean and docked again if it does not fit there.")},
    fields={
        "model": MODEL_FIELD,
        "chains": F("Chains", "Use only these chains of the model (e.g. \"A, B\"). Empty: all. A large model (a "
                              "mitochondrial ribosome, 219k atoms: about 15 s per frame at 8 Å on an RTX PRO 6000) fits faster with only "
                              "the chains around the motion.",
                    section="Model"),
        "drop_chains": DROP_CHAINS_FIELD,
        "dock": F("Dock the model", "Auto: the model's fit to the frame nearest the mean is measured first (CC_mask at "
                                    "the frames' resolution); a model that is not in it (CC_mask under 0.3) is docked "
                                    "there by Fit model into map's global search - every orientation, both hands; the "
                                    "frames are mirrored when the model fits the other hand. Always: dock any model. "
                                    "Off: use the model where it is. A model that still does not fit (CC_mask under 0.2) "
                                    "is refused before any frame is fitted.", section="Model",
                  choices=[["auto", "Auto (when not in the map)"], ["always", "Always"], ["off", "Off"]]),
        "mode": B("Mode", "Series: the mode (1-based) whose series is fitted. 0: the mode of a one-mode series, "
                          "else mode 1 (a series of several modes without mode 1 is refused: give one of its modes)."),
        "frame_kind": B("Frames from", "A Modes3D input. Series: maps along the mode made from the mean and the mode - "
                                       "fast, but the full set's modes, so not cross-validated and without a noise floor "
                                       "for the changes between frames. Reconstructed bins: a Variability maps job "
                                       "reconstructs the particles in bins along the mode first (queued before this "
                                       "job); each bin has half maps, so the fit is cross-validated and the frame "
                                       "nearest the mean, fitted to both of its halves, gives every change a noise "
                                       "floor. A Variability maps input is used as it is.",
                        choices=[["series", "Series (fast preview, not cross-validated)"],
                                 ["bins", "Reconstructed bins (cross-validated, noise floor)"]]),
        "n_bins": F("Bins", "Reconstructed bins: bins along the mode, equal numbers of particles each.", section="Frames"),
        "n_frames": F("Frames", "A Modes3D input: frames of the series made here.", section="Frames"),
        "series_range": F("Series range (SD)", "A Modes3D input: from minus to plus this many standard deviations along "
                                               "the mode.", section="Frames"),
        "resolution_a": F("Resolution of the frames (Å)", "Sets the blur of the map target. 0: the shown resolution "
                                                          "(where their halves agree) of the modes the frames move "
                                                          "along; bins: the coarsest bin's.", section="Frames"),
        "elastic_weight": B("Elastic network weight", "How strongly the model keeps its shape: residue pairs closer "
                                                      "than the cutoff keep their distance. 0: none (the model follows "
                                                      "noise where the density is weak); larger: domains move more as "
                                                      "bodies."),
        "elastic_to": F("Elastic network to", "Rigid-body fit: the distances after the frame's rigid-body stage (the "
                                              "bodies keep their shape, their contacts may change; without a rigid stage "
                                              "the frame's start, as Previous). Start: those of the "
                                              "input model. Previous: those of the frame the fit starts from.",
                        section="Restraints", choices=[["fit", "The rigid-body fit"], ["start", "The input model"],
                                                       ["previous", "The previous frame"]]),
        "fit_half": F("Fit against", "auto: half map 1 of every frame when every frame has half maps (ModeMaps bins: a "
                      "reconstruction per bin), so that half map 2 measures overfitting (CC_mask / Q work vs free per "
                      "frame); else the full frames. 1 or 2: that half; full: the full frames. Series and paths are made "
                      "from the full set's modes: not cross-validated.", section="Restraints",
                      choices=[["auto", "auto"], ["1", "half map 1"], ["2", "half map 2"], ["full", "the full maps"]]),
        "elastic_cutoff_a": F("Elastic network cutoff (Å)", "Residue pairs closer than this are tied.",
                              section="Restraints"),
        "map_weight": F("Map weight", "How strongly the map pulls on the model; 0 = chosen on the first frame by "
                                      "whole-model trials (as Refine model in map), then the same for every frame.", section="Restraints"),
        "iters": F("Iterations", "Minimisation steps per blur level and frame.", section="Restraints"),
        "rigid_bodies": F("Rigid bodies first", "Each frame's fit starts by moving the model's own compact domains as "
                                                "rigid bodies: this many, coarse to fine (e.g. 2,4). The flexible fit "
                                                "alone turns a domain only slowly. Empty: off.", section="Restraints"),
        "domains": F("Rigid bodies", "Auto: found from the motion. Chains: one per chain. Or groups of residue ranges, "
                                     "\"A:1-200, A:300-350; A:201-299; B\".", section="Analysis"),
        "max_domains": F("Most bodies", "Auto: at most this many rigid bodies.", section="Analysis"),
        "validate": F("Fit per frame", "CC_mask and Q-scores of the model against each frame, per residue too.",
                      section="Analysis"),
        "truncate": F("Truncate side chains", "The frames' models written with side chains removed: cb keeps CB, ca the "
                      "CA atoms alone (a CA trace: frames at 8 - 20 Å carry no side-chain information). off: as fitted.",
                      section="Analysis", choices=[["off", "off"], ["cb", "to CB"], ["ca", "CA trace"]]),
        "gpus": GPUS(multi=False),
    })

TYPES["StatePathway"] = dict(
    name="Landscape and pathway",
    blurb="Turns the particles' coordinates along the reproducible modes of a variability job into a free-energy "
          "landscape, G = -kT ln p, after removing each particle's measurement noise; finds its basins (states) with "
          "their populations and free energies and the barriers between them; connects the states by their distances "
          "in the latent space (or in the order you give) and reads the free energy along each connection; makes maps "
          "of the states and of the points between them and reconstructs each state's particles. Given an atomic model it measures which "
          "chains' density each state holds and queues a Model along a motion job that fits the model into the states' "
          "maps along the path and reports what changes between them. Errors come from a bootstrap over micrographs and from the two half "
          "sets. The free energies assume the particles were in equilibrium before plunging and that cooling froze that "
          "ensemble; the states' order has no direction unless you anchor one end.",
    needs="A Modes3D job with at least one reproducible mode; optionally an atomic model and a 3D "
          "classification of the same particles.",
    typical="After a Modes3D job whose first mode reproduces between the half sets: to read populations, barriers and "
            "the order of states along it.",
    inputs={"latent": I("Variability job", "The particles' latent coordinates: a Modes3D job or one of its maps & "
                                           "clusters jobs."),
            "model_job": I("Fitted model", "A Fit model / Refine model job whose model sits in the consensus map "
                                           "(instead of the Atomic model setting, which is docked into the mean map)."),
            "class3d": I("3D classes to compare", "A 3D classification of the same particles: its classes are compared "
                                                  "with the states (reported, not imposed).")},
    fields={
        "modes": B("Modes", "The modes whose coordinates span the landscape, e.g. 1 or 1, 2. Empty: every mode that "
                            "reproduces between the half sets (at most 3)."),
        "allow_unreproducible": F("Allow modes that do not reproduce", "Also measure along modes whose half sets "
                                                                        "disagree. Their landscape is noise.",
                                  section="Landscape"),
        "deconvolve": F("Remove measurement noise", "Deconvolve each particle's coordinate noise from the density. Off: "
                                                    "the density of the measured coordinates, whose barriers are lower "
                                                    "and minima shallower than the true ones.", section="Landscape"),
        "noise": F("Measurement noise from", "Auto: the posterior spread the variability job stored (when it has none "
                                             "stored, it is computed again on the particles). "
                                             "Posterior: always compute it again. Stored only: the stored "
                                             "spread, or none (then nothing is deconvolved).", section="Landscape",
                   choices=[["auto", "Auto"], ["posterior", "Computed again"], ["stored", "Stored only"]]),
        "grid": F("Grid points", "Points per dimension of the landscape grid. 0: 160 in 1D, 64 in 2D, 32 in 3D.",
                  section="Landscape"),
        "temperature_k": F("Temperature (K)", "The sample's temperature before plunging, for kcal/mol (277 K: on "
                                              "ice). Free energies in kT do not depend on it.", section="Landscape"),
        "min_barrier_kt": F("Smallest barrier (kT)", "A basin counts as a state only when the barrier to its "
                                                     "neighbour is at least this and twice its error.",
                            section="States"),
        "min_population": F("Smallest population", "A state holds at least this share of the particles.",
                            section="States"),
        "bootstrap": F("Bootstrap rounds", "Resamplings of the micrographs for the errors of populations, free "
                                           "energies and barriers.", section="States"),
        "core_probability": F("Core probability", "A particle belongs to a state's core (its reconstruction, the "
                                                  "class in the table) when its probability of that basin is at least "
                                                  "this.", section="States"),
        "reconstruct": F("Reconstruct the states", "A gold-standard reconstruction of each state's core particles at "
                                                   "their poses, with half maps and FSC.", section="Maps"),
        "state_res_a": F("Reconstruction limit (Å)", "The state maps are reconstructed to this resolution; "
                                                     "0 = twice the particles' pixel size.", section="Maps"),
        "sym": F("Symmetry", "Symmetry of the reconstructions.", section="Maps"),
        "model": MODEL_FIELD,
        "chains": CHAINS_FIELD,
        "compare_models": F("Compare with models", "Other models (PDB ids or files, comma-separated) docked into the "
                                                   "mean map the same way and scored: which model the map supports.",
                            section="Model"),
        "elastic_weight": F("Elastic network weight", "The models of the states (a Model along a motion job on this "
                                                      "job's states, queued when a model is given): how strongly the "
                                                      "model keeps its shape.", section="Model"),
        "iters": F("Iterations", "Minimisation steps per blur level and frame of that job's fit.", section="Model"),
        "rigid_bodies": F("Rigid bodies first", "Each frame's fit in that job starts by moving the model's compact "
                                                "domains as rigid bodies: this many, coarse to fine (e.g. 2,4). Empty: "
                                                "off.", section="Model"),
        "occupancy_threshold": F("Chain present above", "A chain's density counts as present in a state when its "
                                                        "level there is at least this share of its highest level over "
                                                        "the states (and at least a quarter of a typical chain's).",
                                 section="Changes"),
        "route_order": F("Order of the states", "The states' order along the route, as numbers in the states table "
                                                "(e.g. 2, 1, 3): consecutive states are connected. Empty: the states "
                                                "are connected by their shortest distances in the latent space.",
                         section="Direction"),
        "anchor_state": B("First state", "The state (its number in the states table) that comes first. 0: none - the "
                                         "order of the states is known, its direction is not."),
        "anchor_chain": F("Anchor chain", "Or: the chain (e.g. a tRNA or a factor) whose density marks one end of the "
                                          "route.", section="Direction"),
        "anchor_chain_end": F("That end comes", "The end state holding the anchor chain's density comes first or last.",
                              section="Direction", choices=[["first", "First"], ["last", "Last"]]),
        "seed": F("Seed", "Bootstrap resampling and random half sets.", section="States"),
        "gpus": GPUS(multi=False),
    })

TYPES["ModelMap"] = dict(
    name="Map from model",
    blurb="Computes a map from an atomic model at the resolution, pixel size and box you choose (or another map's or "
          "the particles' grid). It is a map like any other: a starting reference for refinement or classification, a "
          "template for picking or template matching, a basis for a mask.",
    needs="An atomic model: a PDB id, a .pdb / .cif file, or a fitted model.",
    typical="To start a refinement from a known structure (low-pass to 20-30 Å), or to make a template.",
    inputs={"model_job": I("Fitted model", "A Fit model into map job whose model is used (instead of the Atomic model "
                                           "setting)."),
            "grid": I("Same grid as", "A map whose box, pixel size and origin the new map takes (the model stays in "
                                      "that map's frame)."),
            "particles": I("Particles' box", "Particles whose box and pixel size the new map takes (the model "
                                             "centred).")},
    fields={
        "model": MODEL_FIELD,
        "assembly": ASSEMBLY_FIELD,
        "chains": F("Chains", "Use only these chains (e.g. \"A, B\"). Empty: all.", section="Model"),
        "resolution_a": B("Resolution (Å)", "Low-pass the map to this resolution. A refinement's start: 20-30 Å; a "
                                            "template: about the data's resolution."),
        "apix": B("Pixel size (Å)", "Pixel size of the map made; 0 = the grid input's, else a third of the resolution."),
        "box": B("Box (px)", "Box of the map made; 0 = the grid input's, else the model's size plus twice the resolution."),
        "b_factor": F("B-factor (Å²)", "One B-factor for every atom. -1: each atom's own.", section="Density"),
        "filter": F("Low-pass", "Cosine: a sharp edge at the resolution. Gaussian: a smooth fall-off (B = 4 x "
                                "resolution²). None: only the atoms' own B-factors - the map is not low-passed, and the "
                                "resolution is still recorded as the map's resolution, which jobs taking the map read.",
                    section="Density",
                    choices=[["cosine", "Cosine edge"], ["gaussian", "Gaussian"], ["none", "None"]]),
        "centre": F("Centre the model", "Without a grid input: put the model's centre on the box centre (the shift is "
                                        "kept in the map's origin).", section="Density"),
        "sym": SYM("The map's point-group symmetry, recorded for jobs that start from it.", level="advanced",
                   section="Density"),
        "hydrogens": F("Hydrogens", "Include the model's hydrogen atoms (if it has any).", section="Density"),
    })

TYPES["Projections"] = dict(
    name="Generate projections",
    blurb="Projects a map in 2D at the orientations you choose: an even grid over the asymmetric unit of its "
          "symmetry, the six axis views, or your own list of angles - optionally only what lies inside, or outside, a "
          "mask. The projections are a gallery to look at, templates for picking, or images with their angles (RELION "
          ".star) for other programs.",
    needs="A map: any job with one, or your own file (Own map file… makes an Import a map job). A mask for inside / "
          "outside.",
    typical="Templates for picking (15° steps, the map's symmetry); views of a map or of one region of it (a mask, "
            "inside); what the rest of the particle looks like without that region (outside).",
    inputs={"map": I("Map", "The map projected: any job with a map, or one class of a multi-class job."),
            "mask": I("Mask", "With Part projected set to inside or outside: the mask (a Create mask job, a "
                              "refinement's or an imported map's mask).")},
    fields={
        "mode": B("Orientations", "Even: viewing directions spread evenly over the asymmetric unit. Axis views: top, "
                                  "bottom and the four side views along x and y. List: your own angles.",
                  choices=[["even", "Even grid"], ["views", "Axis views (6)"], ["list", "List of angles"]]),
        "step_deg": B("Angular step (°)", "Even grid: the angle between neighbouring directions. 5° gives about 1,650 "
                                          "directions over the sphere without symmetry, 15° about 180; symmetry "
                                          "divides them by its order."),
        "psi_step_deg": F("In-plane step (°)", "Even grid: also turn each projection in the plane in steps of this "
                                               "angle. 0: one in-plane angle (psi 0).", section="Orientations"),
        "sym": SYM("The point group whose asymmetric unit is sampled (C1, Cn, Dn, T, O, I): views related by symmetry "
                   "are made once. Empty: the map job's own symmetry."),
        "hemisphere": F("Leave out mirror views", "Even grid: a view from below is the mirror image of one from "
                                                  "above; leave those out (half the projections). Off for templates "
                                                  "used without mirroring.", section="Orientations"),
        "angles": B("Angles (list)", "List: rot, tilt, psi in degrees (RELION convention), one triple per line or "
                                     "separated by \";\" (e.g. \"0 90 0; 90 90 0\"), or a .star / .csv file with those "
                                     "columns."),
        "cls": F("Class", "When the map input has several classes: which class (1-based). 0: the largest.",
                 section="Map"),
        "mask_mode": B("Part projected", "The whole map; only what is inside the mask (map x mask); or everything "
                                         "but it (map x (1 - mask)). The soft mask is used as it is.",
                       choices=[["none", "The whole map (no mask)"], ["inside", "Inside the mask"],
                                ["outside", "Outside the mask"]]),
        "lowpass_a": F("Low-pass (Å)", "Low-pass the projections to this resolution (a soft edge). 0: none.",
                       section="Images"),
        "box_px": F("Box (px)", "The projections' box. 0: the map's.", section="Images"),
        "apix": F("Pixel size (Å)", "The projections' pixel size; the map is resampled exactly. 0: the map's.",
                  section="Images"),
        "normalize": F("Normalize", "Each projection zero mean and unit standard deviation inside the inscribed "
                                    "circle. Off: plain projections (their intensities comparable between views).",
                       section="Images"),
        "invert": F("Dark protein", "Negate the projections, as particles look in a micrograph. Off: white protein, "
                                    "as 2D class averages and picking templates.", section="Images"),
        "ctf": F("Apply a CTF", "Multiply every projection by the CTF below, as for templates matched against images "
                                "that are not phase-flipped. Not for picking templates.", section="CTF"),
        "defocus_um": F("Defocus (µm)", "With a CTF: the defocus (positive = underfocus).", section="CTF"),
        "kv": F("Voltage (kV)", "With a CTF: the microscope's voltage.", section="CTF"),
        "cs": F("Spherical aberration (mm)", "With a CTF: Cs.", section="CTF"),
        "amp_contrast": F("Amplitude contrast", "With a CTF: the amplitude contrast (0.1 for cryo).", section="CTF"),
    })

TYPES["SymmetryHint"] = dict(
    name="Suggest symmetry",
    blurb="Ranks the point groups a map may have (Cn and Dn up to n = 20, T, O, I) by how well the map matches its "
          "own copy turned by each of the group's rotations, and shows the evidence: the correlation for every "
          "rotation, against a control turn that belongs to no group, and the axes found. It gives a suggestion the user "
          "may confirm; symmetry is never applied unless the user states it in a refinement's Symmetry setting.",
    needs="A map refined without symmetry (C1): any job with one, or your own file (Own map file… makes an Import a "
          "map job). A map made with a symmetry imposed has that symmetry whatever the particles have.",
    typical="Before the first refinement with symmetry: a C1 map from 3D refinement or ab initio, to see which group "
            "its density supports.",
    inputs={"map": I("Map", "The map judged: any job with a map, or one class of a multi-class job.")},
    fields={
        "res_a": B("Compared at (Å)", "The map is low-passed to this resolution before the comparison: coarse "
                                      "enough that noise does not decide, fine enough to tell the subunits apart."),
        "n_max": F("Largest n", "Cn is tried for n = 2 up to this; Dn only for the n whose Cn holds and the two Cn with the "
                    "largest margins, held or not (a missing Dn was not scored); T, O and I always.", section="Search"),
        "cls": F("Class", "When the map input has several classes: which class (1-based). 0: the largest.",
                 section="Map"),
    })

TYPES["SimulateParticles"] = dict(
    name="Simulate particles",
    blurb="Makes a particle stack from a map at known orientations, with a CTF over a range of defocus values, shifts, "
          "noise at the signal-to-noise ratio you set, optional ice-like background noise and a contrast that varies "
          "between particles. The particles are imported like particles from RELION, with their true orientations, "
          "so every particle job can be tested on a data set whose answer is known.",
    needs="A map: any job with one, a Map from model job for an atomic model, or your own file (Own map file… makes an "
          "Import a map job).",
    typical="Checking that a refinement or classification finds the known orientations; testing settings at a given "
            "SNR; a known data set for another program (export the imported job to RELION or cryoSPARC).",
    inputs={"map": I("Map", "The map the particles are projections of: any job with a map, or one class of a "
                            "multi-class job.")},
    fields={
        "n_particles": B("Particles", "How many particles to make. With a list of orientations, 0 makes one particle "
                                      "per listed orientation; a larger number repeats the list."),
        "poses": B("Orientations", "Random: every viewing direction and in-plane angle equally likely. List: your own "
                                   "angles.", choices=[["random", "Random"], ["list", "List of angles"]]),
        "angles": B("Angles (list)", "List: rot, tilt, psi in degrees (RELION convention), one triple per line or "
                                     "separated by \";\", or a .star / .csv file with those columns."),
        "snr": B("Signal-to-noise ratio", "The noise-free images' variance inside the particle circle divided by the "
                                          "noise variance, at contrast 1 (with a contrast spread the set's mean is "
                                          "higher by exp(2 s²)). The noise level is set from the first 512 particles "
                                          "(random poses: a random sample; listed poses: the first 512 of the list, in "
                                          "its order). 0.1 is typical of cryo-EM particles; 0.01 is a hard set."),
        "ice_share": F("Ice-like background", "The share of the noise that passes through each particle's CTF, as "
                                              "the ice and other molecules around a particle do; the rest is white "
                                              "noise. 0 to 0.9.", section="Noise"),
        "bfactor": F("B-factor (Å²)", "How fast the signal falls off with resolution: exp(−B k² / 4). 0: no fall-off.",
                     section="Noise"),
        "scale_sd": F("Contrast spread", "Each particle's signal is multiplied by exp(N(0, s²)), as ice thickness "
                                         "varies the contrast. 0: the same contrast for every particle.",
                      section="Noise"),
        "shift_a": B("Shift (Å)", "Standard deviation of each particle's x and y offset from the box centre. 0: "
                                  "centred."),
        "defocus_min_um": B("Defocus from (µm)", "Each micrograph's defocus is drawn evenly between these two values "
                                                 "(positive = underfocus)."),
        "defocus_max_um": B("Defocus to (µm)", "The largest defocus."),
        "astigmatism_a": F("Astigmatism (Å)", "Defocus U − V of every micrograph, at a random angle. 0: none.",
                           section="CTF"),
        "defocus_spread_a": F("Defocus spread (Å)", "Standard deviation of each particle's defocus about its "
                                                    "micrograph's, as particles sit at different heights in the ice. "
                                                    "0: the micrograph's defocus. Four times it plus half the "
                                                    "astigmatism must stay below the smallest defocus.", section="CTF"),
        "per_micrograph": F("Particles per micrograph", "Particles that share one simulated micrograph and its "
                                                        "defocus (no micrograph image is made).", section="CTF"),
        "kv": F("Voltage (kV)", "The microscope's voltage.", section="CTF"),
        "cs": F("Spherical aberration (mm)", "Cs.", section="CTF"),
        "amp_contrast": F("Amplitude contrast", "The amplitude contrast (0.1 for cryo).", section="CTF"),
        "cls": F("Class", "When the map input has several classes: which class (1-based). 0: the largest.",
                 section="Map"),
        "box_px": F("Box (px)", "The particles' box (even). 0: the map's.", section="Images"),
        "apix": F("Pixel size (Å)", "The particles' pixel size; the map is resampled exactly. 0: the map's.",
                  section="Images"),
        "particle_a": F("Particle size (Å)", "The particle's diameter: the circle the signal is measured in, and the "
                                             "imported set's particle size. 0: from the map (its widest extent above 10 % of its "
                                             "maximum).", section="Images"),
        "seed": F("Random seed", "The same settings and seed make the same particles on the same kind of device (CPU "
                                 "and GPU random numbers differ).", section="Images"),
    })

TYPES["Interfaces"] = dict(
    name="Model interfaces",
    blurb="Finds every interface between the chains (and ligands) of an atomic model, with no map: the buried surface "
          "area, the solvation energy, its P-value and the complexation significance score (PISA's quantities as "
          "fastPISA computes them), hydrogen bonds, salt bridges and disulfides, and the interaction class of each "
          "residue pair (hydrophobic, pi, polar contacts). The page shows the model with its molecular surface: click "
          "an interface to see its residues and bonds in 3D.",
    needs="An atomic model: a PDB id, an AlphaFold DB id, a .pdb / .cif file, or a fitted or refined model.",
    typical="After fitting or refining a model of a complex: which chains hold it together, and through which "
            "residues.",
    inputs={"model_job": I("Model", "A Fit model into map or Refine model in map job whose model is analysed (instead "
                                    "of the Atomic model setting).")},
    fields={
        "model": MODEL_FIELD,
        "assembly": ASSEMBLY_FIELD,
        "chains": CHAINS_FIELD,
        "ligands": B("Ligands", "Hetero groups (ligands, ions, sugars): each its own molecule with its own interfaces "
                                "(as PISA), part of its chain, or left out.",
                     choices=[["separate", "Separate molecules"], ["merge", "Part of their chain"], ["none", "Left out"]]),
        "min_area_a2": F("Smallest interface (Å²)", "Interfaces burying less area are left out of the tables. 0: every "
                                                   "one (as PISA).", section="Analysis"),
        "probe_a": F("Probe radius (Å)", "The solvent probe of the accessible surface (1.4 Å: water, as PISA).",
                     section="Analysis"),
        "points": F("Points per atom", "Surface points per atom (Shrake-Rupley); 480 is fastPISA's reference.",
                    section="Analysis"),
        "surface_spacing_a": F("Surface grid (Å)", "Grid spacing of the molecular surface shown on the page. 0: 1 Å, "
                                                   "coarser for large models.", section="Analysis"),
    })

TYPES["PlaceMolecules"] = dict(
    name="Place molecules",
    blurb="The maps of particle sets drawn at their poses in the tomograms they came from, as one 3D scene: every "
          "particle a copy of its map's surface, with the tomogram as a slice or a slab, coloured by type, class, "
          "score, depth or orientation, with ambient occlusion, shadows and outlines. A placement check correlates "
          "each map at its poses with the tomogram against random rotations. Exports for ChimeraX, ArtiaX (a RELION "
          "star), Blender (glTF) and segmentation tools (the maps pasted into the tomogram's grid); images and movies "
          "from the page or from Python. Single particles are placed on their micrographs (depth from per-particle "
          "defocus), checked by projections against the micrograph, and the micrographs written with the placed "
          "particles subtracted.",
    needs="Particle sets with poses in tomograms (a subtomogram refinement or reconstruction, a subtomogram "
          "classification, or 3D picks with poses) and tomograms of their tilt series (Reconstruct tomograms); or "
          "single particles with 3D poses (a 3D refinement or classification, a CTF refinement, template matching) "
          "on their micrographs.",
    typical="After a subtomogram refinement or classification: where the molecules are, how they are arranged on a "
            "membrane or lattice, which class sits where; figures and movies of the cellular context.",
    inputs={"particles": I("Particle sets", "Particle sets with poses, one molecule type each. A classification gives "
                                            "one type per class; a class card gives that class alone."),
            "maps": I("Maps", "The map of each particle set, in the same order. Empty: each set's own map (each "
                              "class its own)."),
            "segmentation": I("Segmentation", "Membranes (Segment membranes jobs) or label / probability maps (.mrc files "
                                              "named after their tilt series) drawn as surfaces in the tomograms; "
                                              "each copy's distance to them colours by distance to a membrane."),
            "micrographs": I("Micrographs", "Single particles: only these micrographs - a Curate, Starred, Best "
                                            "micrographs or Micrograph subset job's set (a micrograph panel's selection becomes one with "
                                            "Review with these limits), or a Motion & CTF job's."),
            "tomograms": I("Tomograms", "The tomograms to show. Empty: those of the particles' lineage, else the "
                                        "project's newest reconstruction of each tilt series.")},
    fields={
        "particles": B("Particle sets", "The particle sets (job numbers, \"144\" or \"144:2\" for one class), one "
                                        "molecule type each."),
        "maps": B("Maps", "The map of each particle set in the same order: a job (\"25\", \"25:1\") or a .mrc file. "
                          "Empty: each set's own map."),
        "levels": B("Surface levels", "One isosurface level per type, comma-separated, in map units. Empty or 0: the "
                                      "3D viewer's default level of that map. The page changes them too."),
        "colors": F("Colours", "One colour per type (#rrggbb), comma-separated. Empty: the palette.", section="Look"),
        "split_classes": F("One type per class", "A classification without a class chosen gives one type per class, "
                                                 "each with its own map.", section="Particles"),
        "kept_only": F("Kept particles only", "Only the particles the job kept (picks above the threshold).", section="Particles"),
        "series": B("Which micrographs / tilt series", "A number N: the N micrographs (tilt series) with the most "
                    "copies, all types counted, ties by name - 20 by default, so a job on a large data set stays quick. "
                    "Names, comma-separated: those. Empty or all: every one."),
        # (beta-galactosidase, 24 micrographs: 36 s on the CPU, 12 s on one GPU)
        "gpus": F("GPU", "cpu: the job starts at once on the CPU, beside GPU jobs. auto or a GPU number: it waits for "
                         "that GPU and projects the particles, fits the residuals and checks the placement on it "
                         "(single particles; about 3 times faster than on the CPU).",
                  section="Output", free=True, choices=[["cpu", "CPU (starts at once)"], ["auto", "One free GPU"]]),
        "curate": F("Only curated micrographs", "A Curate, Starred, Best micrographs or Micrograph subset job (the micrographs input): "
                    "only the micrographs it accepts, before the number above. 0: all.", section="Particles",
                    job_types=SET_JOBS),
        "max_per_unit": F("Most copies per tomogram", "At most this many copies of each type per tomogram (a random "
                                                      "subset). 0: all.", section="Particles"),
        "check": F("Placement check", "Correlate each map at its poses with the tomogram, with random rotations and "
                                      "random positions as controls.", section="Output"),
        "segmentation": B("Segmentation", "Segment membranes jobs (numbers) or .mrc files on the tomograms' grid, "
                                          "comma-separated."),
        "seg_level": F("Probability level", "The level at which a probability map is cut into pieces (label maps "
                                            "keep their labels).", section="Segmentation"),
        "seg_grid": F("Coarser segmentation file", "How a segmentation file with a larger voxel than the tomogram sits "
                      "on it. Binned: it was made on the tomogram binned by averaging blocks of voxels. Centred: a "
                      "volume of its own with the tomogram's centre (reconstructed at the larger pixel, or cropped "
                      "in Fourier space). The two differ by half a tomogram voxel at bin 2; files on the tomogram's "
                      "own voxel size are not affected.", section="Segmentation",
                      choices=[["binned", "Binned from the tomogram"], ["centred", "Centred volume of its own"]]),
        "paste_volume": F("Pasted volume", "Also write the maps pasted at their poses on each tomogram's grid and a "
                                           "label map (for segmentation tools and overlays).", section="Output"),
        "residual": F("Residual micrographs", "Micrographs: subtract each placed particle's projection (with its CTF "
                                              "and a fitted scale) from its micrograph, and compare the power left at "
                                              "the particles, at picks not placed and at random positions.",
                      section="Output"),
        "residual_max": F("Most residual micrographs", "Residuals of at most this many micrographs (those with the "
                                                       "most particles).", section="Output"),
        "work_apix": F("Working pixel size (Å)", "Micrographs: pixel size of the check and the residuals. 0: 2 Å, or "
                                                 "the micrograph's when coarser.", section="Output"),
        "seed": F("Random seed", "For the random subsets and the check's controls.", section="Output"),
        "surface_rule": F("Surface level rule", "How the default surface level treats the box corners: 2 counts "
                                                "them as noise only when the map's own values say so; 1 always "
                                                "counts them as noise.", section="Output",
                          choices=[[2, "2: from the map's values"], [1, "1: box corners are noise"]]),
    })


TYPES["LigandReport"] = dict(
    name="Ligand report",
    blurb="For each bound ligand of an atomic model: the local resolution and the half-map FSC in its pocket, its "
          "Q-score against the Q expected at that resolution, its correlation, B-factor and atoms inside the contour "
          "against its pocket's, the density the half maps hold where it sits once the rest of the model is "
          "subtracted (an omit test), whether that density defines its pose, its geometry against a dictionary and "
          "its clashes; a verdict (supported, ambiguous, not supported) with the reasons. With several model jobs: "
          "one table over all of them.",
    needs="An atomic model with its ligands in the map's frame (a PDB id or a file with a map job, or fitted, refined "
          "or validated model jobs); half maps for the omit test and the local resolution.",
    typical="Before using or depositing a ligand pose: is the ligand there, in this pose? Over a series of complexes "
            "of one target: which ligands the maps support.",
    inputs={"map": I("Map", "The map (and half maps) the model sits in. Not needed for model jobs, which name their "
                            "own map."),
            "models": I("Models", "Fit model, Refine model or Validate model jobs, each with its own map: one table "
                                  "over all of them.")},
    fields={
        "model": MODEL_FIELD,
        "ligands": B("Ligands", "Which ligands, as chain:name:number (A:LIG:401), a name (LIG), chain:name or "
                                "chain:*:number, comma-separated. Empty: every hetero residue that is not water, an ion, "
                                "a buffer or cryo additive, a lipid or detergent, or a glycan."),
        "include_common": F("Include common groups", "Also report additives, lipids, detergents and glycans (ions and "
                                                     "waters only when named).", section="Ligands"),
        "pocket_a": F("Pocket radius (Å)", "The pocket: the polymer residues with an atom within this distance of the "
                                           "ligand. Its mask holds the local resolution and the pocket FSC.",
                      section="Ligands"),
        "max_ligands": F("Most ligands per model", "The largest ligands first, unless named.", section="Ligands"),
        "cls": B("Class", "For a map job with several maps: the class (1-based). 0: the class with most particles."),
        "use_sharpened": B("Use the sharpened map", "Q-scores, correlations, inclusion and pictures on the map job's "
                                                    "sharpened map (the omit test always uses the half maps)."),
        "resolution_a": F("Map resolution (Å)", "The map's resolution; 0 = the map job's (the EMDB's for an imported entry).",
                          section="Map"),
        "contour": F("Contour level", "Map level for atom inclusion and the pictures. 0: the EMDB's recommended level "
                                      "for an imported EMDB map, else the level enclosing the model's volume.",
                     section="Map"),
        "dictionary": F("Ligand dictionary", "A chem_comp restraint file (.cif, from a ligand builder) for ligands "
                                             "Celeris has no dictionary of: bond and angle rmsd against it.",
                        section="Geometry"),
        "fetch_ccd": F("Fetch the PDB's component entry", "For a ligand without a dictionary: download its Chemical "
                                                          "Component Dictionary entry from RCSB (ideal geometry and "
                                                          "chirality), kept in the project's models/ccd folder.",
                       section="Geometry"),
        "pose_rotations": F("Pose test turns", "Random turns of the ligand about its centre: if many score a Q as high "
                                               "as the modelled pose, the density does not define the pose. 0: no "
                                               "test.", section="Ligands"),
        "models": F("Models", "Model jobs (numbers): the models input.", section="Ligands"),
    })

TYPES["LigandRestraints"] = dict(
    name="Ligand restraints",
    blurb="Makes restraint dictionaries (bonds, angles, torsions, planes, chirality) for compounds the restraint library "
          "does not hold, from a SMILES, an SDF / MOL2 file, a PDB component code or a dictionary file, and writes a "
          "table per compound of what the structure leaves open: charge as written, chiral centres and double bonds without "
          "a hand, cis amides, rings, metals, and the protonation states and tautomers it could be in (listed, never "
          "chosen). With the model that holds the ligand, the dictionary takes the model's atom names and the hand of "
          "centres you left open, and the job reports how far the model's ligand is from the restraints.",
    needs="One line per compound: a SMILES alone, or CODE then its SMILES. A model is optional: without one the dictionary "
          "names its atoms by element and number and leaves open hands open.",
    typical="Before refining a complex with a new compound: make its dictionary here, check the table and the model's "
            "ligand, then give the job to Refine model in map (Ligand restraints input); Exemplar offers the same "
            "dictionaries.",
    inputs={"model_job": I("Model", "Optional. A job holding the model with the ligands (a fit or a refinement): its residues named "
                                    "like a compound give the dictionary its atom names. Or the Atomic model setting.")},
    fields={
        "compounds": B("Compounds", "One compound per line. A SMILES alone is enough (it is named LG1, LG2, ... in the order "
                                    "written, skipping codes the list, the model or the restraint library already use; the "
                                    "job log and summary say which). Or CODE then the source: a SMILES written as the compound "
                                    "is in the complex (its formal charges are the protonation state you state; nothing is "
                                    "protonated for you), `ccd` or `ccd:XYZ` (the PDB Chemical Component Dictionary entry "
                                    "of the code), or a project file (.sdf, .mol, .mol2, or a chem_comp .cif). CODE is the "
                                    "residue name in the model (1-5 letters or digits). A single word that RDKit reads as a "
                                    "molecule (CCO, CO) is a SMILES; write `CO ccd` for the dictionary entry."),
        "model": B("Atomic model", "Optional; a SMILES alone needs none. A PDB id (downloaded once) or a .pdb / .cif file with the "
                                   "ligands: residues named like a code give the dictionary the model's atom names and the hand "
                                   "of centres the SMILES leaves open, and are checked against the restraints. Empty: the "
                                   "model of the Model input, else none."),
        "charges": F("Expected charges", "The net charge you expect per compound (LIG1=-1, LIG2=0). The job refuses a "
                                         "compound whose structure has another charge. Empty: not checked.",
                     section="Compounds"),
        "conformers": F("Conformers", "Embeddings tried per compound; the one with the lowest MMFF94 energy gives the "
                                      "torsion targets.", section="Geometry"),
        "torsions": F("Torsion restraints", "rotatable: one torsion restraint per rotatable bond, at the conformer's value "
                                            "(esd 20 degrees); off: bonds, angles, planes and chirality only.",
                      section="Geometry", choices=(("rotatable", "rotatable"), ("off", "off"))),
        "cis_trans": F("Cis / trans restraints", "on: a restraint for each double bond whose E / Z the SMILES states (from the "
                                                 "SMILES, not from the model) and for each secondary amide, esd 10 degrees; "
                                                 "off: planarity only.",
                       section="Geometry", choices=(("on", "on"), ("off", "off"))),
        "seed": F("Random seed", "The embedding's seed.", section="Geometry"),
    })

TYPES["UnexplainedDensity"] = dict(
    name="Find unexplained density",
    blurb="Density of the map that the atomic model does not explain: the map minus the model's map (scaled to the "
          "map per resolution band inside the model mask), low-passed to the local resolution, in units of the half "
          "maps' noise. Each blob is listed with its volume, z, shape, nearest residues and a mass estimate, classed "
          "(an unmodelled side chain or misfit, a ligand in a pocket, an elongated piece, a large missing domain or "
          "subunit; at the mask's edge or in the solvent: flagged), and tested on the two half maps independently.",
    needs="An atomic model in the map's frame (a fitted, refined or validated model job, or a PDB id or file with a map "
          "job); half maps for the noise and the half-map test, a local-resolution map for the local low-pass.",
    typical="After refining a model: is there density the model leaves out - a ligand, a missing subunit, an "
            "unbuilt loop or side chains - and is it in both half maps?",
    inputs={"model_job": I("Model", "A Fit model, Refine model or Validate model job: its model and the map it sits "
                                    "in."),
            "map": I("Map", "The map (with half maps, mask and local resolution) when not the model job's own; "
                            "needed with a model given as a PDB id or file.")},
    fields={
        "model": MODEL_FIELD,
        "cls": B("Class", "For a map job with several maps: the class (1-based). 0: the class with most particles."),
        "resolution_a": B("Map resolution (Å)", "The map's resolution; 0 = the map job's (or the model job's)."),
        "z_threshold": B("Blob threshold (z)", "Voxels at least this many noise standard deviations above zero form "
                                               "the blobs."),
        "z_peak": F("Blob peak (z)", "A blob is kept when one of its voxels reaches this z.", section="Blobs"),
        "level": F("Blob level", "Voxels of a blob also reach this fraction of the reference level: half the scaled "
                                 "model map's median density at the model's atoms.", section="Blobs"),
        "peak_level": F("Blob peak level", "A voxel of the blob reaches this fraction of the reference level.",
                        section="Blobs"),
        "scale": F("Scaling", "amplitude: each band of the model map gets the map's power in the model mask (less the "
                              "noise's); lsq: least squares, which scales an imperfect model down.",
                   section="Difference", choices=(("amplitude", "amplitude matching"), ("lsq", "least squares"))),
        "halo": F("Subtract the halo", "Subtract the difference's median at each distance from the model inside the "
                                       "particle: the density every model leaves around itself (hydrogens, truncated "
                                       "side chains, the solvent's contrast).", section="Difference"),
        "min_volume_a3": F("Smallest blob (Å³)", "Blobs smaller than this are left out.", section="Blobs"),
        "use_halves": F("Difference of the half maps", "The difference is taken of the half maps' mean (unmasked, "
                                                       "unsharpened); off: of the map itself.", section="Difference"),
        "local_filter": F("Local low-pass", "Low-pass the difference to the local resolution where the map job has a "
                                            "local-resolution map.", section="Difference"),
        "bands": F("Scale bands", "Resolution bands of the model map, each given the map's power (less the noise's) in the "
                                  "model mask.", section="Difference"),
        "mask_radius_a": F("Model mask radius (Å)", "The model mask of the scale fit: within this distance of an atom, "
                                                    "a cosine edge as wide again.", section="Difference"),
        "noise_window_a": F("Noise window (Å)", "The local noise: standard deviation of the half maps' difference in "
                                                "a Gaussian window of this width.", section="Difference"),
        "half_threshold": F("Half-map blob threshold (z)", "Each half map's own blobs, in that half's noise, for the "
                                                           "half-map test.", section="Half-map test"),
        "half_peak": F("Half-map blob peak (z)", "The peak a half map's blob must reach.", section="Half-map test"),
        "cv_z": F("Confirmation (z)", "A half map's blob is confirmed when the other half's mean over it is this many "
                                      "standard deviations of such means (random places in the halves' noise) above "
                                      "zero. Reproducible = found and confirmed in both halves.",
                  section="Half-map test"),
        "large_kda": F("Large blob (kDa)", "A blob of at least this mass is a missing domain or subunit when enough of "
                                          "its median voxel lies away from the model (Away from the model), else density along the model.",
                       section="Classes"),
        "away_a": F("Away from the model (Å)", "A large blob whose median voxel lies at least this far from the nearest "
                                               "atom counts as a missing domain or subunit; closer, as density along "
                                               "the model.", section="Classes"),
        "ligand_min_a3": F("Ligand volume from (Å³)", "The volume range of ligand-sized blobs in a pocket.",
                           section="Classes"),
        "ligand_max_a3": F("Ligand volume to (Å³)", "The upper end of the ligand-sized range.", section="Classes"),
        "max_blobs": F("Most blobs listed", "The highest integrated z first.", section="Blobs"),
        "write_halves": F("Write the half maps' z maps", "Also write each half map's difference in z (two more maps "
                                                         "of the box's size).", section="Half-map test"),
    })

TYPES["ParticleSets"] = dict(
    name="Join, split or filter particles",
    blurb="Joins particle jobs into one, keeps the particles inside ranges of their values, takes a random subset or "
          "a number per micrograph, and splits them into subsets (random, by micrograph, by time, by optics group or "
          "by filament). No image is copied unless you ask for new image files.",
    needs="One or more jobs with particles: extractions, selections, refinements, one class of a classification. "
          "Joined particles need the same box and pixel size.",
    typical="To pool two datasets or two selections, to try a step on a random 20k first, to compare two halves of a "
            "collection, or to write a set into fewer, larger image files.",
    inputs={"particles": I("Particles", "The particle jobs to join (one is enough to filter or split it). A particle "
                                        "in several of them is taken once, from the first.")},
    fields={
        "particles": B("Particles", "The particle jobs (kept from the inputs above)."),
        "rules": B("Keep values in ranges", "Only particles inside every range: score >= 0.2, defocus 5000..25000, "
                                           "ctf_fit_res <= 6. The values are those of Select particles by their "
                                           "values (Choose on histograms…). Empty: all."),
        "remove_duplicates": F("Remove duplicates", "Per micrograph, of particles closer than the distance below only "
                                                    "the best-fitting one stays (box or aligned centres, also across "
                                                    "the joined inputs). On by default; off is an expert override: a "
                                                    "refinement's half-set record then judges duplicates in its halves.",
                               section="Duplicates"),
        "duplicate_a": F("Duplicate distance (Å)", "Picks closer than this count as one particle; "
                                                  "0 = half the picking diameter, as the refinements use.",
                         section="Duplicates"),
        "per_optics_group": F("At most per optics group", "Particles per optics group, chosen at random. 0: no limit.",
                              section="Subset"),
        "per_micrograph": F("At most per micrograph", "Particles per micrograph, chosen at random. 0: no limit.",
                            section="Subset"),
        "fraction": B("Share kept", "This share of the particles, chosen at random (after the limits per group and "
                                    "micrograph). 1: all."),
        "max_particles": B("At most", "Keep at most this many particles, chosen at random. 0: all."),
        "split": B("Split into subsets", "Random: particles at random (a filament stays whole). By micrograph: whole "
                                         "micrographs at random. By time: in the order the movies were imported. By "
                                         "optics group: one subset per group. Each subset is a job of its own; "
                                         "job:k names subset k.",
                   choices=[["none", "No split"], ["random", "Random"], ["micrograph", "By micrograph"],
                            ["time", "By time (movie order)"], ["optics_group", "By optics group"],
                            ["filament", "By filament"]]),
        "n_sets": B("Number of subsets", "Split into this many subsets of about equal size (or give the size below)."),
        "set_size": B("Particles per subset", "Split into subsets of this many particles, the last one smaller."),
        "seed": F("Random seed", "The same seed gives the same particles and subsets.", section="Subset"),
        "stacks": B("Image files", "No copy: the particles are read where they are (no disk used). Write new files: "
                                   "the images copied into new stacks (white protein), e.g. fewer, larger files.",
                    choices=[["reference", "No copy"], ["write", "Write new files"]]),
        "n_stacks": F("Number of image files", "New files: this many (at most one per particle). 0: by the "
                                               "particles per file, or one per micrograph.", section="New image files"),
        "per_stack": F("Particles per image file", "New files: this many particles in each. 0: by the number of "
                                                   "files, or one per micrograph.", section="New image files"),
        "dtype": F("MRC precision", "New files when the project's particle stacks are MRC: float16 (half the "
                                    "space), float32, or automatic: float16 when every image read is float16. "
                                    "Unused by the compact formats.",
                   choices=[["auto", "Automatic"], ["float16", "float16"], ["float32", "float32"]],
                   section="New image files"),
    })

TYPES["ExportParticles"] = dict(
    name="Export particles",
    blurb="Writes the particles of any job as files RELION and cryoSPARC import: a .star and / or a .cs with the images, "
          "CTF, optics, poses, half sets and classes where they exist. Its page gives the exact import steps for each "
          "program.",
    needs="Any job with particles: an extraction, a selection, a 2D or 3D alignment, CTF refinement, polishing, or one "
          "class of a classification.",
    typical="To go on in RELION or cryoSPARC, or to check a result there.",
    inputs={"particles": I("Particles", "The particles to export, with this job's poses if it has any."),
            "poses": I("Poses", "Other poses than the particles job's own (matched by particle). None: no poses.")},
    fields={
        "format": B("Program", "Which files to write.", choices=[["both", "RELION and cryoSPARC"], ["relion", "RELION (.star)"],
                                                                  ["cryosparc", "cryoSPARC (.star, .cs, .csg)"]]),
        "stacks": B("Image files", "Link: the export's stacks/ folder links to the project's image files and the files "
                                   "name them by absolute path (no disk used; the project must stay where it is). Copy: "
                                   "copies, named relative to the export folder (run there; the folder can be moved).",
                    choices=[["link", "Link (absolute paths)"], ["copy", "Copy (relative paths)"]]),
        "relion_optics": F("Fitted optics for RELION", "For particles whose CTF refinement applied beam tilt and "
                           "magnification on the fly (their stored images are not corrected). In the optics table: "
                           "RELION corrects them itself. Corrected images: new stacks are written. cryoSPARC always gets "
                           "corrected images: its optics fields' signs could not be checked.",
                           choices=[["columns", "In the optics table"], ["corrected", "Corrected images"]],
                           section="Optics"),
        "rejected": F("Rejected particles", "A selection job: export the particles it rejected instead of those it kept.",
                      section="Which particles"),
        "classes": F("Classes", "Only these classes (numbers from 1) of a classification; empty: all.",
                     section="Which particles"),
        "out_dir": F("Output folder", "Empty: export/ in this job's folder. Absolute, or relative to the project.",
                     section="Files"),
        "precision": F("MRC precision", "Compact particle stacks (particle image format int8) are written as MRC "
                       "stacks for the other programs. Float16 (values beyond its range: float32) is read by RELION 4 "
                       "and cryoSPARC 4 and later; float32 by older programs, at twice the size. Stacks that are MRC "
                       "already are linked or copied as they are.",
                       choices=[["float16", "Float16"], ["float32", "Float32"]], section="Files"),
        "keep_mrc": F("Keep MRC copies for later exports", "Compact stacks only. Off: their MRC copies are written into "
                      "this export's folder alone. On: kept in the extraction's data folder (stacks_mrc), reused by "
                      "later exports and linked from here; the Project storage card counts and clears them as a cache.",
                      section="Files"),
    })

TYPES["ImportMicrographs"] = dict(
    name="Import micrographs",
    blurb="Brings motion-corrected micrographs (.mrc, or single-image .tif) into the project without their movies, "
          "with their CTF fitted here or taken from cryoSPARC or RELION. Picking and every job after it take them as "
          "they take a Motion & CTF job's micrographs.",
    needs="A folder or pattern of micrograph files; for a CTF from elsewhere, a cryoSPARC exposures .cs / .csg (Patch "
          "CTF, CTFFIND or Curate Exposures) or a RELION micrographs_ctf.star.",
    typical="When the movies are gone or were processed elsewhere: pick here, then extract here or send the picks back "
            "(Export picks). Polishing needs movies and is not possible on these micrographs; CTF refinement is.",
    inputs={},
    fields={
        "micrographs": B("Micrographs", "A folder (every .mrc / .mrcs / .tif / .tiff in it and below) or a pattern such "
                                        "as /data/run1/**/*_doseweighted.mrc. Empty with a CTF file: the micrographs "
                                        "that file names."),
        "ctf": B("CTF", "Fit: fitted here per micrograph, with local defocus (as Motion & CTF; GPU). cryoSPARC / RELION: "
                        "taken from their file (matched to the micrographs by file name). None: no CTF (negative "
                        "stain).", choices=[["fit", "Fit here"], ["cryosparc", "From cryoSPARC exposures"],
                                            ["relion", "From a RELION micrographs_ctf.star"], ["none", "None"]]),
        "ctf_file": B("CTF file", "cryoSPARC: the exposures .cs or .csg of a Patch CTF / CTFFIND / Curate Exposures "
                                  "job (e.g. J5/J5_exposures_accepted.csg). RELION: a CtfFind job's micrographs_ctf.star."),
        "project_dir": F("Base folder of relative paths", "The cryoSPARC / RELION project folder the CTF file's "
                                                          "micrograph paths start from. Empty: found from the file's "
                                                          "location.", section="Input"),
        "apix": B("Pixel size (Å)", "Of the micrographs. 0: from the CTF file, else from the first file's header."),
        "kv": B("Voltage (kV)", "Acceleration voltage. A CTF file's own value is used when it has one."),
        "cs_mm": B("Cs (mm)", "Spherical aberration. A CTF file's own value is used when it has one."),
        "amp_contrast": F("Amplitude contrast", "Fraction (0.1 for cryo, 0.15 or more for stain). A CTF file's own "
                                                "value is used when it has one.", section="Optics"),
        "dose_total": F("Total dose (e/Å²)", "For the record only: the micrographs are not dose-weighted again. 0: not "
                                              "known.", section="Optics"),
        "phase_flip": F("Phase flip only", "The particle jobs flip the phases only (no amplitude weighting): for "
                                           "negative stain or low resolution.", section="Optics"),
        "stain": F("Negative stain", "The sample is negatively stained: the jobs after this one start from stain "
                                     "defaults.", section="Input"),
        "copy_micrographs": F("Copy the micrographs", "Copy them into the project instead of reading them where they "
                                                      "are (they must then stay there). TIFF images are always "
                                                      "written as MRC.", section="Files"),
        "root": F("Base folder of names", "The folder whose sub-folders are kept in the micrographs' names. Empty: "
                                          "their common parent.", section="Files"),
        "ctf_res_lo_a": F("CTF fit: low resolution (Å)", "Low-resolution end of the fit band (CTF fit).",
                          section="CTF fit"),
        "ctf_res_hi_a": F("CTF fit: high resolution (Å)", "High-resolution end of the fit band (CTF fit); stops "
                                                          "short of the 3.7 Å ice ring.", section="CTF fit"),
        "defocus_min_a": F("CTF fit: lowest defocus (Å)", "Defocus search range, nearest to focus.", section="CTF fit"),
        "defocus_max_a": F("CTF fit: highest defocus (Å)", "Defocus search range, furthest from focus.",
                           section="CTF fit"),
        "patch_ctf": F("Local defocus", "A defocus plane per micrograph (CTF fit only): auto applies it when the "
                                        "tilt is clear, measure only records it.", section="CTF fit",
                       choices=[["auto", "Auto"], ["apply", "Apply"], ["measure", "Measure only"], ["off", "Off"]]),
    })

TYPES["ImportPicks"] = dict(
    name="Import particle locations",
    blurb="Maps particle coordinates from another program (cryoSPARC, RELION, crYOLO, EMAN, Topaz or a plain text table) "
          "onto this project's micrographs: the micrographs are matched by file name, the coordinates scaled to their "
          "pixels, and the orientation is checked on the micrographs themselves. The result is a set of picks like any "
          "picking job's; particle images are not needed.",
    needs="The project's micrographs (Motion & CTF or Import micrographs) and the coordinate files: a cryoSPARC particles "
          ".cs / .csg, a RELION particles .star, autopick.star or coordinate .star files, crYOLO .cbox, EMAN .box, "
          "Topaz .txt or x y text.",
    typical="Particles picked or selected elsewhere, re-extracted here from the project's own micrographs (Extract next). "
            "Run it with Preview on first when the two programs' micrographs may differ in orientation or pixel size.",
    inputs={"micrographs": I("Micrographs", "The project's micrographs the picks belong on: a Motion & CTF or Import "
                                            "micrographs job of the same session.")},
    fields={
        "files": B("Coordinate files", "A file, several separated by commas, a folder (every coordinate file in it) or a "
                                       "pattern such as /data/picks/*.box. A cryoSPARC .csg reads the .cs files beside it."),
        "format": F("Format", "Auto: from each file's extension and columns.", section="Files",
                    choices=[["auto", "Auto"], ["cryosparc", "cryoSPARC .cs / .csg"], ["relion", "RELION .star"],
                             ["cryolo", "crYOLO .cbox"], ["eman", "EMAN .box (box corners)"], ["topaz", "Topaz .txt"],
                             ["text", "x y text"]]),
        "project_dir": F("Base folder of relative paths", "The RELION project folder the paths in an autopick.star start "
                                                          "from. Empty: found above the file.", section="Files"),
        "diameter_a": B("Particle diameter (Å)", "Used for the extraction box, the duplicate distance and the check. 0: "
                                                 "the project's sample, else two thirds of the other program's particle "
                                                 "box (particles with images), else the box width of an EMAN / crYOLO "
                                                 "box file."),
        "source_apix": F("Source pixel size (Å)", "Of the micrographs the coordinates refer to. 0: from the file when it "
                                                  "has it.", section="Mapping"),
        "scale": F("Scale", "Factor from the other program's micrograph pixels to ours (0.5 for super-resolution "
                            "micrographs there). 0: from the micrographs' shapes, else their pixel sizes, else 1 (the "
                            "job stops when the picks then reach beyond the micrographs).", section="Mapping"),
        "flip_y": B("Mirror top to bottom", "y → height − 1 − y: the other program's micrographs have the other row order "
                                            "(RELION's micrographs of TIFF movies are the mirror of ours unless Motion & "
                                            "CTF had Flip y on). The check tells you when this is needed."),
        "flip_x": F("Mirror left to right", "x → width − 1 − x.", section="Mapping"),
        "transpose": F("Swap x and y", "Before scaling and mirroring.", section="Mapping"),
        "offset_x_a": F("Offset x (Å)", "Added to every x after the mapping (the check reports a systematic offset).",
                        section="Mapping"),
        "offset_y_a": F("Offset y (Å)", "Added to every y after the mapping.", section="Mapping"),
        "recenter": F("Re-centre on the alignment", "Move each pick by its alignment shift (RELION's origin, cryoSPARC's "
                                                    "2D / 3D shift) to the aligned centre.", section="Mapping"),
        "outside": F("Picks outside the micrograph", "Drop or keep picks whose centre lies outside their micrograph.",
                     section="Picks", choices=[["drop", "Drop"], ["keep", "Keep"]]),
        "min_distance_a": F("Duplicate distance (Å)", "Picks of one micrograph closer than this are one particle; the "
                                                      "higher score is kept. 0: half the particle diameter.",
                            section="Picks"),
        "name_regex": F("Name pattern", "A regular expression that finds the micrograph's name in both programs' file "
                                        "names (its first group, else the whole match). Empty: automatic matching.",
                        section="Names"),
        "check": B("Orientation check", "Refuse: the job fails, naming the setting, when the picks fit the micrographs "
                                        "clearly better mirrored. Warn: the picks are written with a warning.",
                   choices=[["refuse", "Refuse a mapping that does not fit"], ["warn", "Warn only"], ["off", "Off"]]),
        "check_micrographs": F("Micrographs checked", "At most this many, those with the most picks first, until 2,000 "
                                                      "picks. 0: 500. Of them at most 30 are read from their files "
                                                      "(micrographs without a preview of the dashboard's).",
                               section="Check"),
        "dark": F("Dark particles", "Particles darker than the background (cryo-EM); off for negative stain. The sign "
                                    "of the check, and what Extract inverts.", section="Check"),
        "preview": B("Preview first", "Stop after the matching and the check and wait: the match table and the check "
                                      "on the page, then Write the picks."),
    })

TYPES["ExportPicks"] = dict(
    name="Export picks",
    blurb="Writes the picks of a picking job as particle locations for RELION (coordinate files and micrographs_ctf.star) "
          "and cryoSPARC (a .star for Import Particle Stack, matched to its exposures), to extract them there. Its page "
          "gives the exact import steps.",
    needs="A picking job: Pick, ManualPick, DeepPick, ReviewPicks, TemplateMatch, FilamentPick or FilamentNet.",
    typical="To extract and process the particles picked here in RELION or cryoSPARC, e.g. on micrographs imported "
            "from cryoSPARC (Import micrographs).",
    inputs={"picks": I("Picks", "The picking job whose kept picks are exported.")},
    fields={
        "format": B("Program", "Which files to write.", choices=[["both", "RELION and cryoSPARC"],
                                                                  ["relion", "RELION (coordinate .star files)"],
                                                                  ["cryosparc", "cryoSPARC (.star, .cs)"]]),
        "micrograph_names": F("Micrograph names", "Auto: as the CTF file named them when the micrographs came from "
                                                  "cryoSPARC / RELION (so that program finds its own micrographs), else "
                                                  "absolute paths. Path: absolute paths. Name: file names only.",
                              section="Files", choices=[["auto", "Auto"], ["path", "Absolute paths"],
                                                        ["name", "File names"]]),
        "out_dir": F("Output folder", "Empty: export/ in this job's folder. Absolute, or relative to the project.",
                     section="Files"),
    })

TYPES["ImportMap"] = dict(
    name="Import a map",
    blurb="Brings a 3D map from a file (.mrc / .map / .ccp4) or from the EMDB into the project, with its half maps "
          "and a mask if you have them, so it can be used wherever a map is: as the reference of a refinement or "
          "classification, a template, for a mask, sharpening, density modification or validation.",
    needs="A map file, or an EMDB entry number.",
    typical="To start a refinement from a published or earlier map, to compare with one, or to sharpen / "
            "density-modify half maps made elsewhere.",
    inputs={},
    fields={
        "path": B("Map file", "The map (.mrc, .map or .ccp4; absolute, or relative to the project). Empty: the EMDB "
                              "entry below."),
        "emdb_id": B("EMDB entry", "Instead of a file: the entry to download (e.g. 11638 or EMD-11638); its half "
                                   "maps come too when they were deposited."),
        "pdb_id": B("PDB entry", "Optional: a PDB entry (e.g. 7A4M) whose model is downloaded with the map, in the "
                                 "map's frame. Without a map file or EMDB entry, the EMDB map the entry names comes "
                                 "too."),
        "half1": B("Half map 1", "Optional: the first unfiltered half map (give both). With half maps the job "
                                 "measures the resolution and the map can be sharpened or density-modified."),
        "half2": B("Half map 2", "Optional: the second unfiltered half map."),
        "mask": B("Mask file", "Optional: a mask .mrc for the map (resampled to the map's grid if needed); mask "
                               "inputs and settings can then take this job."),
        "apix": B("Pixel size (Å)", "Set it when the map file's header is wrong or empty; 0 = the header's."),
        "sym": SYM("The map's point-group symmetry (C1, Cn, Dn, T, O or I); a refinement started from it uses "
                   "this frame (nothing is imposed on the map here)."),
        "resolution_a": B("Resolution (Å)", "The map's resolution, if you know it. 0: from the half maps' FSC (0.143, "
                                            "masked and corrected), else unknown."),
        "flip_hand": F("Flip the hand", "Mirror the map (and half maps and mask), e.g. for a map of the wrong hand.",
                       section="Changes"),
        "invert": F("Invert contrast", "For a map whose density is negative (dark protein).", section="Changes"),
        "link": F("Link instead of copy", "Link the files into the job instead of copying them (saves disk space; the "
                                          "original files must then stay where they are). Files that are changed "
                                          "(pixel size, hand, contrast, padding) are always written as copies.",
                  section="Files"),
        "emdb_halves": F("EMDB half maps", "Also download the entry's deposited half maps.", section="Files"),
    })

TYPES["DownloadEMPIAR"] = dict(
    name="Download from EMPIAR",
    blurb="Fetches files of a public EMPIAR entry onto this machine - the whole entry, chosen folders, or only the "
          "first few movies for a quick try - over https (several connections, resumable), with your own Aspera "
          "program, or over FTP. Every file is checked by its size (and by the entry's checksums where it publishes "
          "them); the entry's metadata (title, pixel size, voltage, Cs, dose, detector, EMDB / PDB entries) is kept "
          "with the job, and Import then Motion & CTF start from it.",
    needs="An EMPIAR entry number (e.g. 10204) and the disk space; nothing else.",
    typical="To try Celeris on public data, to reprocess a deposited data set, or to fetch a test subset (first 3 "
            "movies and the gain reference) before downloading everything.",
    inputs={},
    fields={
        "entry": B("EMPIAR entry", "The entry's number, e.g. 10204 or EMPIAR-10204. Look it up to see its folders, "
                                   "sizes and what EMPIAR states about the data."),
        "files": B("Folders or patterns", "What to fetch, relative to the entry's folder: folders (data) or patterns "
                                          "(data/*.tif, **/*gain*; * also crosses folders), comma-separated. Empty: "
                                          "the whole entry. Tick folders in the tree above to fill it."),
        "first_n": B("First N movies only", "Only the first N movies (by name) of the selection, with the gain "
                                            "reference and the other small files: a quick try before the whole set. "
                                            "0: all."),
        "best_n": B("Best N micrographs", "Only the N best movies / micrographs by the entry's own metadata: the most "
                                          "deposited particles first, then the finest CTF fit. Needs the star files "
                                          "to rank by. 0: all."),
        "rank_by": B("Rank by (star files)", "The entry's RELION star files, comma-separated paths in the entry (e.g. "
                                             "data/classX_particles.star, data/micrographs_ctf.star): particles stars "
                                             "count particles per micrograph, a micrographs star gives each one's CTF "
                                             "fit. They are fetched first and kept with the download."),
        "dest": B("Destination folder", "Where the files go, keeping the entry's folders. Empty: downloads/EMPIAR-<id> "
                                        "in the project. Any folder works (another disk); the free space there is "
                                        "checked before anything is fetched."),
        "method": B("Method", "https: resumable, several connections at once (the default). Aspera: your own ascp "
                              "program and key file (often faster; Celeris never downloads either). FTP: when https is "
                              "blocked.",
                    choices=[["https", "https (resumable, several connections)"], ["aspera", "Aspera (your own ascp)"],
                             ["ftp", "FTP"]]),
        "ascp": B("ascp program", "Aspera only: the path to your ascp program (from IBM Aspera Connect or the Aspera "
                                  "CLI), e.g. ~/.aspera/connect/bin/ascp."),
        "aspera_key": B("Aspera key file", "Aspera only: the key file for EBI's public Aspera server, as EMPIAR's "
                                           "FAQ describes (kept where you saved it; only its path is used)."),
        "exclude": F("Leave out", "Patterns of files not to fetch, e.g. *.jpg, data/gain_old.mrc.", section="Files"),
        "connections": F("Connections", "How many connections (https / FTP) or ascp sessions (Aspera) at once; EBI "
                                        "gives about 1 MB/s each (16 Aspera sessions: 13 MB/s). Large files are cut "
                                        "into parts fetched together over https.", section="Transfer"),
        "ftp_fallback": F("FTP when https fails", "A part that fails over https several times in a row goes on over "
                                                  "FTP.", section="Transfer"),
        "aspera_user": F("Aspera login", "The login EMPIAR's FAQ gives for public downloads.", section="Aspera"),
        "aspera_rate": F("Aspera target rate", "ascp's -l (e.g. 200M = 200 Mbit/s); lower it if transfers fail.",
                         section="Aspera"),
    })

TYPES["MultiBody"] = dict(
    name="Multi-body refinement",
    blurb="Refines several rigid parts of a flexible particle separately (each against the particle with the other "
          "parts subtracted) and finds the main motions between them (Nakane et al. 2018).",
    needs="Particles, a consensus 3D refinement, and a Create mask job per body (two or more).",
    typical="When a consensus map has one sharp and one blurred domain that moves as a rigid body.",
    inputs={"particles": I("Particles", "The particles of the consensus refinement."),
            "poses": I("Consensus refinement", "The refinement whose poses and half sets start every body.")},
    fields={
        "body_masks": B("Body masks", "Create mask jobs (numbers, e.g. \"21, 22\") or .mrc masks, one per body, on "
                                      "the consensus map; together they should cover the particle, overlapping a "
                                      "little."),
        "n_iter": B("Iterations", "Rounds of local searches of every body and reconstruction."),
        "res_start_a": F("Starting resolution (Å)", "First alignment resolution. 0: the consensus resolution, at "
                                                    "least 10 Å.", section="Alignment"),
        "step_deg": F("Starting angular step (°)", "The first search step, halved every iteration from the second; "
                                                   "0 = from the resolution and the bodies' size.", section="Alignment"),
        "min_step_deg": F("Finest angular step (°)", "The step does not go below this.", section="Alignment"),
        "n_local": F("Local search width", "Steps searched on each side of the current orientation, per rotation axis.",
                     section="Alignment"),
        "sigma_ang_deg": F("Rotation prior (°)", "How far a body is expected to turn from the consensus pose "
                                                 "(RELION's sigma_ang).", section="Priors"),
        "sigma_shift_a": F("Shift prior (Å)", "How far a body's centre is expected to move in the image. 0: 3 "
                                                  "pixels. A body turning about a hinge far from its centre moves its "
                                                  "centre too.",
                           section="Priors"),
        "max_res_a": F("Finest resolution loaded (Å)", "Images are read up to this resolution; 0 = Nyquist.", section="Performance"),
        "diameter_a": F("Particle diameter (Å)", "For the particle images' mask. 0: from the extraction.",
                        section="Masking"),
        "n_modes": F("Motions written", "Principal motions written as map series.", section="Output"),
        "n_frames": F("Frames per motion", "Maps per motion, from -2 to +2 standard deviations.", section="Output"),
        "motion_check": F("Test motions against pose noise", "Each particle's body poses are found again on two "
                                                             "independent halves of its image frequencies; a motion "
                                                             "whose scores do not agree between them is marked noise. "
                                                             "About doubles the run time.", section="Output"),
        "gpus": GPUS(),
    })


from .deeppick import UI as _DEEPPICK                                    # noqa: E402  (the module keeps its own entry)
TYPES["DeepPick"] = _DEEPPICK
from .denoise import UI as _DENOISE                                      # noqa: E402  (the module keeps its own entry)
TYPES["Denoise"] = _DENOISE
from .dewedge import UI as _DEWEDGE                                      # noqa: E402  (the module keeps its own entry)
TYPES["TomoDewedge"] = _DEWEDGE
from .reviewpicks import UI as _REVIEWPICKS                              # noqa: E402
TYPES["ReviewPicks"] = _REVIEWPICKS
from .tm2d import UI as _TM2D                                            # noqa: E402
TYPES["TemplateMatch"] = _TM2D
from .filamentpick import UI as _FILAMENTPICK                            # noqa: E402
TYPES["FilamentPick"] = _FILAMENTPICK
from .filamentnet import UI as _FILAMENTNET                              # noqa: E402
TYPES["FilamentNet"] = _FILAMENTNET
from .tomohandpick import UI as _TOMOHANDPICK                            # noqa: E402
TYPES["TomoHandPick"] = _TOMOHANDPICK



# ------------------------------------------------------------------------------------------------ tomography
TOMO_EXCLUDE = F("Leave out tilts", "Tilts not used, as series:ZValue (e.g. TS_01:39) or a ZValue for every tilt "
                                    "series (the ZValue is the tilt's number in its .mdoc).", section="Tilts")

TOMO_EXCLUDE_SERIES = F("Leave out tilt series", "Whole tilt series not used, by name or pattern (e.g. TS_046, NAV_*): "
                                                 "shown as not aligned, without a tomogram or picks, as a series "
                                                 "that could not be aligned.", section="Tilts")

TYPES["TomoImport"] = dict(
    name="Import tilt series",
    blurb="Registers tilt series from their SerialEM .mdoc files and tilt movies, from tilt stacks with their tilt "
          "angles, or from a RELION 5 tilt_series.star; the files stay where they are.",
    needs="The .mdoc files (and the tilt movies), tilt stacks (.st / .mrc with .rawtlt / .tlt), or a RELION 5 "
          "tilt-series STAR file.",
    typical="The first job of a tomography project; then Tilt motion correction & CTF, or Align tilt series when "
            "the star already has tilt images. With alignments made by AreTomo, IMOD or Warp, the series are aligned "
            "as imported: Reconstruct tomograms follows.",
    inputs={"tilts": I("Tilt series imported before (optional)",
                       "Tilt series already imported or motion-corrected here, to give them the alignments of "
                       "another program (Alignments of another program). Leave the files below empty then.")},
    fields={
        "mdoc": B("mdoc files", "A folder (every .mdoc in it) or a pattern such as /data/mdoc/TS_*.mdoc. Each .mdoc is "
                                "one tilt series; the tilts are put in acquisition order and their pre-exposure "
                                "is the dose of the tilts taken before."),
        "frames": B("Tilt movies folder", "Where the tilt movies named in the .mdoc files are. Empty: next to the "
                                          ".mdoc files or in a frames folder beside them."),
        "star": B("RELION tilt_series.star", "Instead of .mdoc files: a RELION 5 tilt-series STAR file from any "
                                             "tomography job (Import, MotionCorr, CtfFind, ExcludeTiltImages, "
                                             "AlignTiltSeries, ...). Its tilt images, CTF and alignment come along."),
        "stacks": B("Tilt stacks", "Instead of .mdoc files: tilt stacks (IMOD .st, .mrc or .mrcs; one tilt per "
                                   "image), a folder or a pattern. Each needs its tilt angles beside it (same name, "
                                   ".rawtlt or .tlt); the acquisition order comes from a .order file or an .mdoc "
                                   "beside it, else the dose-symmetric order from 0° is assumed. Set the pixel "
                                   "size, the dose per tilt and the tilt-axis angle when nothing beside the stack "
                                   "records them."),
        "names": F("Only these tilt series", "Tilt-series names to import (e.g. TS_01, TS_03). Empty: all.",
                   section="Tilts"),
        "apix": B("Movie pixel size (Å)", "Pixel size of the tilt movies (super-resolution if they are). 0: from the "
                                          "RELION star, or from the .mdoc's PixelSpacing / Binning scaled to the "
                                          "movies' frame width (the summary says how it was found)."),
        "dose_per_tilt": B("Dose per tilt (e⁻/Å²)", "Electron dose of each tilt image. 0: the .mdoc's ExposureDose "
                                                    "(often 0: then this must be set). With tilt series imported "
                                                    "before: 0 keeps their pre-exposures, a value sets them again in "
                                                    "acquisition order. A value given here wins over an alignment's "
                                                    "dose."),
        "tilt_axis_deg": B("Tilt-axis angle (°)", "Nominal angle of the tilt axis in the images (from the x axis, "
                                                  "counter-clockwise; the RELION / IMOD convention). Empty: the "
                                                  ".mdoc's. Tilt-series alignment refines it."),
        "hand": F("Defocus handedness", "RELION's rlnTomoHand: whether defocus increases or decreases with height "
                                        "in the sample. -1 for the RELION 5 tutorial data.", section="Optics",
                  choices=[[-1, "-1"], [1, "1"]]),
        "kv": F("Voltage (kV)", "Acceleration voltage of the microscope.", section="Optics"),
        "cs_mm": F("Spherical aberration (mm)", "Spherical aberration (Cs) of the objective lens.", section="Optics"),
        "amp_contrast": F("Amplitude contrast", "Fraction of amplitude contrast in the CTF model.", section="Optics"),
        "exclude": TOMO_EXCLUDE,
        "alignments": B("Alignments of another program", "Tilt-series alignments made elsewhere, matched to the "
                        "series by name: a folder (searched with its subfolders) or a pattern of AreTomo .aln files, "
                        "IMOD .xf files (with the .tlt, .xtilt and tilt.com beside them) or Warp tilt-series .xml / "
                        ".tomostar files. Each alignment must describe these tilt images (the same orientation; "
                        "binning is allowed). The series are then aligned as imported.", section="Alignment"),
        "alignment_format": F("Alignment format", "Which program wrote the alignments; auto: by the file extension.",
                              section="Alignment", choices=[["auto", "auto"], ["aretomo", "AreTomo .aln"],
                                                            ["imod", "IMOD .xf"], ["warp", "Warp .xml / .tomostar"]]),
        "alignment_apix": F("Alignment pixel size (Å)", "Pixel size of the images the alignments were made on. 0: from "
                            "the image size the alignment records (AreTomo, IMOD tilt.com, an IMOD stack beside the "
                            ".xf) compared with the tilt images, else the tilt images' own.", section="Alignment"),
        "alignment_dose": F("Dose from the alignment", "auto: each tilt's pre-exposure is taken from the alignment "
                            "file when it records one (Warp .xml Dose, .tomostar wrpDose) and no dose per tilt is "
                            "given; keep: the tilt series' own pre-exposures.", section="Alignment",
                            choices=[["auto", "auto"], ["keep", "keep"]]),
        "alignment_grids": F("Warp local model", "image: Warp's per-tilt image grid (GridMovement) and its sample "
                             "deformation (GridVolumeWarp) are fitted as an image warp per tilt; off: only the "
                             "global alignment is imported. Warp's per-tilt angle grids (GridAngle) have no "
                             "equivalent here.", section="Alignment",
                             choices=[["off", "off"], ["image", "image"]]),
        "alignment_grid_nodes": F("Warp local model grid", "Control points of that image warp, along x and y: auto "
                                  "uses the size of Warp's own image grid (6 x 4 from M), at most 8 per axis; or "
                                  "for example 3x3.", section="Alignment"),
        "alignment_volume_a": F("Warp tomogram size (Å)", "x,y,z size of the tomogram Warp's volume deformation "
                                "refers to: the tomogram size of the Warp processing settings times their pixel "
                                "size. Empty: the volume deformation is left out.", section="Alignment"),
        "ctf_angle_frame": F("Astigmatism-angle frame of the star", "Only for a RELION star with a CTF. auto: the "
                             "astigmatism angles are read in the image frame (RELION's), except where the star says "
                             "otherwise (Celeris writes the frame into its stars) or, in a star without that note, "
                             "tilts whose tilt images and astigmatism are those of a Celeris Tilt motion correction & "
                             "CTF job old enough to have stored strip-fitted angles relative to the tilt axis: those "
                             "are turned by the axis. image: as written. strip: as auto, and every other tilt that "
                             "was fitted on a strip (by its tilt and the image size) is turned by the star's tilt "
                             "axis too - for a star written by an older Celeris whose project is gone; tilts a "
                             "Celeris job holds with another astigmatism stay as written. legacy: as written and "
                             "not recorded as image frame - what imports made before this setting did; their "
                             "later jobs warn where the angles are such strip fits.",
                             section="Optics", choices=[["auto", "auto"], ["image", "image"], ["strip", "strip"],
                                                        ["legacy", "legacy (as imports before this setting)"]]),
    })

TYPES["TomoMotionCtf"] = dict(
    name="Tilt motion correction & CTF",
    blurb="Aligns the frames of every tilt movie, applies dose weighting from the tilt's pre-exposure, writes the "
          "tilt images with their even / odd frame sums and fits each tilt's CTF.",
    needs="Tilt series from Import tilt series.",
    typical="After Import tilt series; then Align tilt series.",
    inputs={"tilts": I("Tilt series", "The Import tilt series job, or an earlier Tilt motion correction & CTF job: "
                                      "its tilt images are used as they are and only the CTF is fitted again (along "
                                      "the set's tilt axis, or the Tilt-axis angle given here).")},
    fields={
        "bin": B("Binning", "Fourier binning of the frames: 2 turns super-resolution movies into physical pixels."),
        "gain": B("Gain reference", "Path of the gain reference (.mrc / .tif); its orientation is found "
                                    "automatically. Empty: the movies are gain-corrected."),
        "flip_y": F("Flip frames in y (RELION convention)",
                    "Mirror the frames in y after reading. Automatic: TIFF movies are flipped, as RELION reads them "
                    "(SerialEM stores TIFF rows top-down, its MRC files and the .mdoc's tilt axis bottom-up); MRC and "
                    "EER movies are read as stored. A mirrored frame gives a mirrored tomogram, which the defocus "
                    "gradient cannot detect: if the job reports that the tilt images are mirrored against the .mdoc, "
                    "run it again with the other value.", section="Input",
                    choices=[["auto", "Automatic (TIFF: flipped)"], ["yes", "Yes"], ["no", "No"]]),
        "patches": F("Local motion patches", "Patches per side for local motion. 0: whole-frame only - a tilt movie "
                                             "has too little dose for patches.", section="Motion"),
        "use_movies": F("Use the movies", "Motion-correct the tilt movies where there are. Off: tilt images "
                                          "imported from a RELION star are used as they are.", section="Input"),
        "ctf": F("CTF", "Fit the CTF of every tilt, keep a CTF imported from RELION where there is one, or none (the "
                        "alignment does not need it).",
                 section="CTF", choices=[["fit", "Fit every tilt"], ["keep", "Keep the imported CTF"], ["none", "None"]]),
        "res_lo_a": F("CTF fit: lowest resolution (Å)", "Low-resolution end of the CTF fit.", section="CTF"),
        "res_hi_a": F("CTF fit: highest resolution (Å)", "High-resolution end of the CTF fit; tilt images have "
                                                         "little dose, so their Thon rings fade early.", section="CTF"),
        "df_min_a": F("Lowest defocus searched (Å)", "Lower end of the defocus search.", section="CTF"),
        "df_max_a": F("Highest defocus searched (Å)", "Upper end of the defocus search.", section="CTF"),
        "df_search_a": F("Search around the nominal defocus (Å)", "With a nominal defocus in the .mdoc, defocus is "
                                                                  "searched only this far from it (also above the highest "
                                                                  "defocus); a tilt whose fit there cannot be trusted is "
                                                                  "fitted again over the whole range. 0: the whole range.",
                         section="CTF"),
        "df_consistency_a": F("Consistency with the series (Å)", "Tilts whose defocus is further than this from the "
                                                                 "series' median are fitted again near it (a noisy "
                                                                 "tilt can fit a wrong ring pattern). 0: no second "
                                                                 "pass.", section="CTF"),
        "strip_spread_a": F("Defocus spread in the CTF strip (Å)", "The CTF is fitted on a strip along the tilt "
                                                                   "axis whose defocus varies by at most this much, "
                                                                   "so the Thon rings of tilted images stay sharp.",
                            section="CTF"),
        "ctf_method": F("CTF fit", "Strip: each tilt on its own, on a strip along the tilt axis. Whole series: "
                                   "every tile of every tilt fitted at the defocus the tilt geometry gives it, with "
                                   "the astigmatism, the specimen's tilt offset and its thickness shared by the "
                                   "series.", section="CTF",
                        choices=[["strip", "Strip along the tilt axis, per tilt"], ["series", "Whole series"]]),
        "sample_tilt": F("Sample tilt (lamellae)", "Also measure each tilt's sample tilt from how its defocus changes "
                                                   "across it, and an upper bound on the sample's thickness from where "
                                                   "its Thon rings fade (CTFFIND5's model). The summary gives the "
                                                   "median tilt and the tightest bound, normal to the sample: the "
                                                   "sample is at most that thick.", section="CTF"),
        "measure_gradient": F("Measure the defocus gradient", "Fit a defocus plane on every tilt above 10°: its "
                                                              "slope against the tilt angle checks the geometry.",
                              section="CTF"),
        "axis_search": F("Check the tilt axis", "Compare the .mdoc's tilt axis with the one the tilt images show and "
                                                "with the defocus gradient. Movies saved turned or mirrored against the "
                                                "camera frame of the .mdoc are found as one turn or mirror for the whole "
                                                "set, used for every later series once two more series agree than "
                                                "disagree, and the CTF "
                                                "of series fitted before is fitted again along it. A series whose "
                                                "images clearly disagree keeps its own axis; the job warns.",
                         section="Input"),
        "tilt_axis_deg": F("Tilt-axis angle (°)", "The nominal tilt axis of every series instead of the input's (for "
                                                  "a known turn or mirror). Empty: the input's. Still checked against "
                                                  "the images when Check the tilt axis is on.", section="Input"),
        "dtype": F("Tilt-image precision on disk", "16-bit takes half the disk space.", section="Output",
                   choices=DTYPE_CHOICES),
        "gpus": GPUS_SHARED(),
    })

TYPES["TomoAlign"] = dict(
    name="Align tilt series",
    blurb="Finds the tilt axis and the shift of every tilt: gold fiducials (or image patches) are tracked through "
          "the series and their 3D positions fitted together with the alignment.",
    needs="Tilt images: Tilt motion correction & CTF, or a RELION star imported with them.",
    typical="After Tilt motion correction & CTF; then Reconstruct tomograms.",
    inputs={"tilts": I("Tilt images", "The tilt series whose images are aligned (a Tilt alignment polishing job: its "
                                      "particle-refined alignment is one of the engines compared)."),
            "picks": I("Particles (optional)", "Particles picked in a tomogram of these tilts (any earlier alignment): "
                                               "every engine is then scored at them, and half of them move the "
                                               "features and sharpness engines - an alignment refined for the particles "
                                               "you will average.")},
    fields={
        "engine": B("Alignment engine", "Automatic: gold beads (when found), tracked patches, cross-correlation of "
                                        "neighbouring tilts, the robust bundle with grouped variables, compact 3D "
                                        "features, their sharpness (also from the cross-correlation start), the bundle "
                                        "adjustment with magnification and deformation, and the input's own alignment "
                                        "are each run and scored by how well every tilt is predicted from the others "
                                        "at compact features (feature hold-out); the best is kept, and the page lists "
                                        "every engine's scores. Engines compared changes the list. Or force one "
                                        "engine.",
                    choices=[["auto", "Automatic (best by the referee)"], ["gold", "Gold fiducials"],
                             ["contours", "Tracked patches"], ["grouped", "Robust bundle, grouped variables, local areas"],
                             ["features", "3D features"],
                             ["bundle", "Bundle with magnification and deformation"],
                             ["sharpness", "Sharpness (autofocus) of 3D features"],
                             ["xcorr", "Cross-correlation of neighbouring tilts only"],
                             ["reproject", "Patches + reprojection rounds"], ["projection", "Projection matching"],
                             ["input", "The input's own alignment"],
                             ["progressive", "Progressive projection matching"],
                             ["classic", "Single route (no engine comparison)"]]),
        "auto_engines": F("Engines compared", "Automatic engine: the engines run and scored (e.g. contours, features). "
                                              "Empty: gold, contours, xcorr, grouped, features, sharpness (also from the xcorr start), bundle and the input's own alignment.",
                          section="Alignment"),
        "bead_gate": F("No progressive on gold series", "Progressive projection matching never runs on a series "
                                                        "where gold beads are found on two of the three tilts nearest "
                                                        "0°, whether it is the automatic engine's candidate, listed in "
                                                        "the engines or chosen as the engine (bead tracks align it).",
                       section="Alignment"),
        # (on a thick lamella, EMPIAR-10988 TS_027, it was chosen and the ribosome average went from 30.8 to 23.1 A; on
        # the thinner TS_026 it was not chosen)
        "auto_progressive": F("Progressive as a candidate", "Automatic engine, with the bead check on (bead_gate): on "
                                                            "series without gold beads, progressive projection "
                                                            "matching also runs and the hold-out decides as for the "
                                                            "others. It is chosen most often on thick lamellae.",
                              section="Alignment"),
        "fiducial_nm": B("Fiducial diameter (nm)", "Diameter of the gold beads. 0: no fiducials - image patches "
                                                   "are tracked instead."),
        "apix": F("Alignment pixel size (Å)", "The tilt images are binned to this for alignment; a fiducial should "
                                              "be at least ~8 pixels across.", section="Alignment"),
        "n_landmarks": F("Landmarks", "Most fiducials (or patches) tracked.", section="Alignment"),
        "patch_a": F("Patch size (Å)", "Size of the tracked patch. 0: 2.5 fiducial diameters, or 640 Å without "
                                       "fiducials.", section="Alignment"),
        "search_a": F("Search radius (Å)", "How far from its predicted position a landmark is looked for while "
                                           "tracking.", section="Alignment"),
        "find_beads": F("Check for gold first", "Look for gold beads on the tilt nearest 0°; none found "
                                                "(lamellae, in situ): aligned as without fiducials, with a warning.",
                        section="Alignment"),
        "patch_method": F("Without fiducials", "Tracked patches: texture patches followed and solved like beads "
                                               "(closest to IMOD's and to fiducial alignments; too few patches: "
                                               "projection matching instead). Projection matching: each tilt against "
                                               "the reprojection of the others. Read by the classic engine only: the "
                                               "automatic engine's candidates set their own.", section="Alignment",
                          choices=[["landmarks", "Tracked patches"], ["projection", "Projection matching"]]),
        "tracker": F("Patch tracker", "Contours: patches on a grid followed from tilt to tilt with a forward-backward "
                                      "check, new ones seeded where they thin out, each followed patch cut into pieces "
                                      "of a few tilts (the default). Seeded once: patches seeded on the 0° tilt and "
                                      "followed to the ends. Read by the classic engine without fiducials and by "
                                      "projection matching's tilt-axis landmarks (engine projection, or the "
                                      "automatic engine's projection candidate, with the tilt axis fitted); the "
                                      "automatic engine's classic candidate always uses contours.",
                     section="Alignment", choices=[["contours", "Contours"], ["seeded", "Seeded once"]]),
        "contour_len": F("Tilts per patch piece", "Contours: each followed patch is cut into pieces of this many "
                                                  "tilts, each its own 3D point (a patch of a thick sample is no rigid "
                                                  "point over the whole series). 0: one piece.", section="Alignment"),
        "contour_overlap": F("Piece overlap (tilts)", "Contours: tilts shared by consecutive pieces of a patch.",
                             section="Alignment"),
        "bead_seeds_nm": F("Gold with patches (nm)", "Contours: gold beads of this diameter on the 0° tilt are "
                                                     "followed too, each as one whole landmark, and measured again "
                                                     "against their mean image. 0: patches only.", section="Alignment"),
        # (no gain measured in tests)
        "warp_grid": F("Local warp grid", "A smooth image warp per tilt (n x n control values) solved with the "
                                          "landmarks; tomograms and particle extraction apply it. 0: none (default), "
                                          "-1: chosen by held-out landmarks, 2 or 3: that grid.", section="Alignment"),
        # (moved a thick lamella towards IMOD's alignment but thin samples away from it)
        "reproject_rounds": F("Reprojection rounds", "Experimental: after the landmarks, each tilt's shift measured "
                                                     "patch by patch against the reprojection of the tomogram made "
                                                     "without it, this many rounds. It can help a thick lamella and "
                                                     "harm thin samples. 0: none. Read by the classic engine without "
                                                     "fiducials and by projection matching's tilt-axis landmarks "
                                                     "(with the tilt axis fitted); the automatic engine's classic "
                                                     "candidate uses none.",
                              section="Alignment"),
        "thickness_a": F("Reprojected thickness (Å)", "Projection matching: thickness of the volume reprojected "
                                                      "(only its specimen slab is used).", section="Alignment"),
        "landmark_angles": F("Tilt angles from landmarks", "Projection matching: also each tilt's axis and tilt "
                                                           "angle from patches tracked at the matched shifts.",
                             section="Alignment"),
        "fit_psi": F("Refine the tilt axis", "Solve the tilt-axis angle; off keeps the nominal one.",
                     section="Alignment"),
        "axis_common_line": F("Check the tilt axis by the common line", "On a series without gold, check the "
                                                                         "tilt axis the landmarks gave against the "
                                                                         "common line of the aligned images and start "
                                                                         "from the common line's axis when both halves "
                                                                         "of the field agree on it.",
                              section="Alignment"),
        "axis_search": F("Find the tilt axis in the images", "Look for the tilt axis over the whole half circle; "
                                                             "when the nominal one is clearly worse and further off "
                                                             "than the search range, the alignment starts from the "
                                                             "one found (the job warns).", section="Alignment"),
        "psi_range_deg": F("Tilt-axis search range (°)", "Searched on both sides of the nominal tilt axis.",
                           section="Alignment"),
        "min_ncc": F("Weakest match kept", "Normalised correlation below which a landmark is not counted as found "
                                           "in a tilt.", section="Alignment"),
        "specimen_thickness_a": F("Specimen thickness (Å)", "Progressive engine: the thickness of the lamella or ice "
                                                            "its references are made in. 0: estimated from a "
                                                            "tomogram.", section="Alignment"),
        # (on 47 lamellae aretomo was better than settle; with the slab measured again it was level with AreTomo2's
        # alignment, not better)
        "prog_control": F("Progressive: pass control", "settle: passes until the largest move is under half a pixel, "
                                                     "peaks searched within 200 Å. aretomo: the whole image searched, "
                                                     "the first pass kept, stop under 2 px, a pass that moves more "
                                                     "than the one before is undone (Zheng et al. 2022; the "
                                                     "default).", section="Alignment",
                          choices=[["aretomo", "Whole image, undo a growing pass (default)"], ["settle", "Settle"]]),
        "prog_reslab": F("Progressive: slab again after pass 1", "The specimen's centre and thickness (unless given) "
                                                                 "measured again from a tomogram at the first pass's "
                                                                 "shifts.", section="Alignment"),
        "retrack": F("Track lost tilts again", "Tilts whose beads or patches the trackers lose (the coarse shift off "
                                               "by more than the search radius) are tracked again in wider windows, "
                                               "and a gold alignment with beads on every tilt is kept by engine auto.",
                     section="Alignment"),
        "min_ncc_retry": F("Weakest match on a second try", "Above 0: when patch tracking leaves too few landmarks, it "
                                                            "is tried once more with matches down to this correlation "
                                                            "before projection matching.", section="Alignment"),
        "axis_consensus": F("One tilt axis for the session", "Series whose own tilt axis stayed at the nominal value or "
                                                             "lies far from the others' median are aligned again from "
                                                             "that median.", section="Alignment"),
        "min_fraction": F("Landmark coverage", "Landmarks found in a smaller share of the tilts are dropped.",
                          section="Alignment"),
        "exclude": TOMO_EXCLUDE,
        "max_tilt_deg": F("Highest tilt used (°)", "Tilts beyond this angle are left out. 0: all.", section="Tilts"),
        "exclude_series": TOMO_EXCLUDE_SERIES,
        "reject_tilts": F("Leave out tilts that do not follow", "Automatic: a tilt that matches none of its "
                                                                "neighbours, shows less than the coverage below of the "
                                                                "0° tilt's area, or stays out of line with its "
                                                                "neighbours after alignment is left out and the series "
                                                                "aligned again without it (the page lists each one and "
                                                                "why). Off: every tilt is kept.", section="Tilts",
                          choices=[["auto", "Automatic"], ["off", "Off: keep every tilt"]]),
        "reject_jump_a": F("Largest jump kept (Å)", "A tilt further out of line with its neighbours than this after "
                                                    "alignment is left out.", section="Tilts"),
        "reject_coverage": F("Least area in view", "A tilt showing less than this share of the area the 0° tilt "
                                                   "shows is left out (the stage moved the area out of view).",
                             section="Tilts"),
        "reject_max_share": F("Most tilts left out", "When more than this share of a series' tilts would be left "
                                                     "out, the series is reported as not aligned instead.",
                              section="Tilts"),
        "gpus": GPUS_SHARED(),
    })

TYPES["TomoReconstruct"] = dict(
    name="Reconstruct tomograms",
    blurb="Weighted back-projection of the aligned tilt series into binned tomograms, with even / odd half "
          "tomograms; optionally CTF phase-flipped or deconvolved for contrast.",
    needs="Aligned tilt series: Align tilt series, a RELION AlignTiltSeries star imported, or the corrected series "
          "of Tilt CTF refinement / Tilt alignment polishing.",
    typical="After Align tilt series; the tomograms are for looking at and picking. After Tilt CTF refinement or Tilt "
            "alignment polishing: tomograms with the refined shifts, image warp and defocus.",
    inputs={"tilts": I("Aligned tilt series", "The aligned tilt series: an alignment, or a Tilt CTF refinement / Tilt "
                                              "alignment polishing job (its corrected shifts, image warp, defocus and "
                                              "left-out tilts are used).")},
    fields={
        "apix": B("Voxel size (Å)", "Pixel size of the tomogram: binned (10 Å is RELION's default for picking)."),
        "thickness_a": B("Thickness (Å)", "Thickness of the reconstructed slab, centred on the alignment's centre "
                                          "(the fiducials' mean height)."),
        "size_a": F("Size x, y (Å)", "Extent of the tomogram. Empty: the tilt images' field of view.",
                    section="Geometry"),
        "field": F("Field of view from", "With no size given: the tilt images' extents laid out in the tomogram's "
                   "frame, where the tilt axis runs along y (width and height are swapped when the axis lies nearer "
                   "the images' x, as for a rectangular detector with the axis near 90°), or the images' x and y as "
                   "they are (tomograms made before this setting).", section="Geometry",
                   choices=[["axis", "The images, turned with the tilt axis"], ["image", "The images' x and y"]]),
        "z_offset_a": F("Height offset (Å)", "Moves the slab up or down.", section="Geometry"),
        "halves": F("Half tomograms", "Also reconstruct the even and odd frame sums separately (for denoising and "
                                      "their correlation, a quality check).", section="Output"),
        "half_split": F("Halves from", "Frames: the even and odd frame sums of each tilt. Tilts: every other tilt "
                                       "(for tilt series without movies, such as imported stacks); such halves agree "
                                       "only at low resolution, where neighbouring tilts' planes overlap.",
                        section="Output",
                        choices=[["frames", "even / odd frames"], ["tilts", "even / odd tilts"]]),
        "ctf": B("CTF correction", "None (as RELION's tomograms), phase flip, or a deconvolution by a Wiener filter, which gives "
                                   "more contrast for looking and picking.",
                 choices=[["none", "None"], ["flip", "Phase flip"], ["deconv", "Deconvolution"]]),
        "deconv_strength": F("Deconvolution strength", "Higher: more contrast boost at low resolution.",
                             section="CTF"),
        "deconv_falloff": F("Deconvolution fall-off", "Higher: the assumed signal falls faster with resolution "
                                                      "(smoother result).", section="CTF"),
        "lowpass_a": F("Low-pass (Å)", "Extra low-pass filter. 0: none.", section="Output"),
        "weighting": F("Weighting", "SIRT-approximating (the default, 30 iterations): a filter that "
                       "approximates N SIRT iterations (N: SIRT iterations), the ramp's low frequencies weighted as N "
                       "iterations would leave them (Zeng 2012) - more contrast at low resolution, smoother noise. Template matching on such "
                       "tomograms needs the cut-off from a phase-randomised copy (Pick in tomograms does this by "
                       "itself). On 11 public tilt series reconstructed at 10 Å, the tomograms deposited at the CryoET "
                       "Data Portal held 1.8 to 12 times the ramp's share of power at 600 to 200 Å and were closest to "
                       "the SIRT-approximating filter with 20 to 100 or more iterations. On 12 such series with annotated "
                       "ribosomes, template matching, the pretrained picker and blob picking found them as well or "
                       "better on tomograms with this filter than with the ramp. Ramp: weighted back-projection, "
                       "the textbook filter, more fine detail and more noise. Particles extracted from tilt stacks are "
                       "cut from the tilt images and do not depend on this; Crop subtomograms cuts from the tomograms "
                       "and keeps it. None: a plain back-projection.",
                       section="Weighting",
                       choices=[["ramp", "Ramp (weighted back-projection)"], ["sirt_like", "SIRT-approximating filter"],
                                ["none", "None (plain back-projection)"]]),
        "sirt_iterations": F("SIRT iterations", "N of the filter that approximates N SIRT iterations. "
                             "Fewer: smoother, more low-resolution contrast; many: close to the ramp.",
                             section="Weighting"),
        "dtype": F("Precision on disk", "16-bit takes half the disk space.", section="Output", choices=DTYPE_CHOICES),
        "erase_gold": B("Erase gold beads", "Find the gold fiducials in 3D and fill their disks in every tilt with "
                                            "noise of the surroundings before back-projection: no bead streaks in the "
                                            "tomograms (the recorded tilts are kept). Auto: where the gold check finds "
                                            "beads (lamellae without gold: nothing). Takes about twice the time with "
                                            "half tomograms.",
                        choices=[["off", "Off"], ["auto", "Auto (where there is gold)"], ["on", "On"]]),
        "gold_nm": F("Gold diameter (nm)", "The fiducials' diameter.", section="Gold"),
        "exclude_series": TOMO_EXCLUDE_SERIES,
        "gpus": GPUS_SHARED(),
    })


TYPES["TomoPick"] = dict(
    name="Pick in tomograms",
    blurb="Finds particles in 3D: template matching with a reference map (the template gets the tomogram's missing "
          "wedge and CTF), blobs of a diameter, spheres such as vesicles and virus-like particles with particles "
          "spread over their surfaces, filaments traced in 3D with segments along them, or a network learned from "
          "a few hundred of your picks (or from filaments you trust), or a network trained in advance on public "
          "annotations (an option for large particles such as ribosomes); or takes RELION 5 picks or sphere "
          "annotations.",
    needs="Tomograms from Reconstruct tomograms, or a Denoise / Fill the missing wedge job of them (for RELION "
          "picks: any aligned tilt series).",
    typical="After Reconstruct tomograms (or Denoise tomograms); then Extract tilt stacks.",
    inputs={"tomograms": I("Tomograms", "The Reconstruct tomograms job, or a Denoise / Fill the missing wedge job of "
                                        "one to pick in its copies (or an aligned tilt-series job for RELION "
                                        "picks).")},
    fields={
        "mode": B("Picking mode", "Template matching with a map, blobs (solid spheres of a diameter), spheres (shells "
                                  "found over a range of radii, particles sampled on their surfaces with the surface "
                                  "normal as their pose prior), filaments (traced in 3D, segments along them with "
                                  "the filament's direction as their pose prior), particles on segmented membranes "
                                  "or hand-drawn surfaces (the membrane normal as their pose prior), RELION "
                                  "particles, or RELION sphere annotations.",
                  choices=[["template", "Template matching"], ["blob", "Blobs"], ["spheres", "Spheres (surfaces)"],
                           ["filament", "Filaments"], ["membrane", "On membranes or drawn surfaces"],
                           ["star", "RELION particles.star"],
                           ["annotations", "RELION sphere annotations"], ["learned", "Learned from your picks"],
                           ["filament_net", "Filaments, learned from yours"],
                           ["pretrained", "Pretrained network (large particles, no picks needed)"]]),
        "reference": B("Reference map", "Template matching: the map to look for (.mrc, dense = bright); it is "
                                        "resampled to the tomogram's voxel size."),
        "diameter_a": B("Diameter (Å)", "Blobs and learned: the particle diameter. Template matching: the mask "
                                        "diameter (0: 0.9 x the reference's box). Pretrained: the particle diameter "
                                        "(needed for the generic class; 0 for a trained class: its own)."),
        "symmetry": SYM("Template matching: the reference's symmetry. Cn makes the in-plane search n times shorter."),
        "angle_step_deg": F("Angular step (°)", "Rotations searched in template matching: smaller is slower (the "
                                                "number of rotations grows as 1 / step³). 0: automatic, the step "
                                                "that moves the particle's edge by one resolution element of the "
                                                "low-pass (low-pass / diameter, in radians).", section="Search"),
        "search": F("Search", "Template matching: Cascade searches coarsely first (a coarser rotation grid, "
                              "optionally on a binned tomogram), then refines every promising position at the "
                              "angular step - the same picks as the full search in a fraction of the time. Exhaustive "
                              "scores every rotation at every voxel (needed for the peak shape filter and the "
                              "scrambled template).", section="Search",
                    choices=[["cascade", "Cascade (coarse to fine)"], ["exhaustive", "Exhaustive"],
                             ["legacy", "Exhaustive, voxel by voxel (slower)"]]),
        "sieve_step_deg": F("Coarse angular step (°)", "Cascade: the angular step of the first, coarse search. 0: "
                                                       "twice the angular step, at most twice the step the low-pass "
                                                       "supports, never finer than the angular step.", section="Search"),
        "sieve_apix": F("Coarse voxel size (Å)", "Cascade: bin the tomogram to this for the coarse search. 0: "
                                                 "automatic (the particle about 14 voxels across, at most half the "
                                                 "low-pass, never finer than the matching voxel size).", section="Search"),
        "site_z": F("Coarse search cut (sigma)", "Cascade: positions scoring this many standard deviations above the "
                                                 "coarse search's mean are refined. 0: 5.", section="Search"),
        "pick_apix": F("Matching voxel size (Å)", "Bin the tomogram to this for matching (faster). 0: automatic "
                                                  "(template matching: 12.8 Å; spheres: a sixth of the shell "
                                                  "thickness; filaments: a sixth of the width; learned: a sixteenth of "
                                                  "the diameter; otherwise as it is). "
                                                  "-1: the tomogram as it is. Only ever coarser than the tomogram.",
                                 section="Search"),
        "lowpass_a": F("Low-pass (Å)", "Resolution the tomogram and template are compared at. 0: 2.5 voxels (for "
                                       "spheres: two thirds of the shell thickness).", section="Filters"),
        "highpass_a": F("High-pass (Å)", "Removes gradients larger than this. 0: twice the particle diameter (four "
                                         "times the largest sphere radius; learned: three times the diameter).",
                       section="Filters"),
        "ctf": F("CTF in the template", "Give the template the tilts' CTF and dose weighting, as the tomogram has "
                                        "them.", section="Filters"),
        "wedge": F("Missing wedge in the template", "Give the template the tomogram's missing wedge (from the tilt "
                                                    "angles).", section="Filters"),
        "invert": F("Dark particles", "Particles are dark in the tomogram (a reconstruction of micrographs). Off for "
                                      "tomograms with white particles.", section="Filters"),
        "min_distance_a": F("Smallest distance (Å)", "Picks closer than this are one pick. 0: 0.8 x the diameter. "
                            "On membranes: no two picks of a tomogram closer than this, across all its surfaces "
                            "(touching vesicles); 0: only each surface's own spacing.", section="Picks"),
        "max_candidates": F("Most candidates per tomogram", "Candidates kept per tomogram before the threshold.",
                            section="Picks"),
        "threshold": B("Score threshold", "Keep candidates scoring at least this (normalised cross-correlation; "
                                          "learned: the network's probability; filaments: the filament's median "
                                          "line score in noise standard deviations, whole filaments kept or "
                                          "dropped). Empty: automatic - template matching: the Cut-off "
                                          "rule (by default the same search on a phase-randomised copy of the tomogram "
                                          "after a cascade search or on denoised / wedge-filled / SIRT-like "
                                          "tomograms; an exhaustive search on a raw tomogram: the noise of the "
                                          "candidates' scores); blobs: Blob threshold rule; spheres with Fit each "
                                          "sphere: their completeness; other modes: the noise of the candidates' "
                                          "scores; learned: Automatic threshold; filaments: about one filament of a "
                                          "phase-randomised copy of the tomogram above it."),
        "threshold_k": F("Automatic threshold strictness", "The automatic threshold is this many robust standard "
                                                           "deviations above the median candidate.", section="Picks"),
        "blob_threshold": F("Blob threshold rule", "Blob mode, automatic threshold. Noise: the candidates are taken as "
                            "mostly noise (a sparse sample). Split: the scores are split into background and "
                            "particles, for crowded cells where most candidates are dense objects (ribosomes in 7 "
                            "cellular series: a higher F1 than Noise on 16 of 21 tomograms); it keeps far too many "
                            "in a sparse sample.",
                            section="Picks", choices=[["noise", "Noise (sparse samples)"],
                                                      ["split", "Split (crowded cells)"]]),
        "margin_a": F("Edge margin (Å)", "Drop picks this close to the tomogram's edges.", section="Picks"),
        "radius_min_a": B("Smallest sphere radius (Å)", "Spheres: the smallest radius looked for."),
        "radius_max_a": B("Largest sphere radius (Å)", "Spheres: the largest radius looked for."),
        # (HIV-1 Gag virus-like particles with their membrane: ~120 A)
        "shell_width_a": F("Shell thickness (Å)", "Spheres: thickness of the shell's density (a membrane ~40 Å; "
                                                  "virus-like particles with their membrane and capsid layer ~120 Å).",
                           section="Spheres"),
        "radius_offset_a": F("Radius offset (Å)", "Spheres: put the particles this far outside (+) or inside (-) the "
                                                  "shell.", section="Spheres"),
        "sphere_refine": F("Fit each sphere", "Spheres: fit each candidate sphere's centre and radius on the tomogram "
                                              "along the directions its tilts can show, and keep spheres by how "
                                              "complete their shell is instead of by the shell score.",
                           section="Spheres"),
        "sphere_completeness": F("Shell completeness kept", "Spheres, fitted: the share (0-1) of a sphere's visible "
                                                            "directions that must hold the shell when no threshold "
                                                            "is given.", section="Spheres"),
        "spacing_a": B("Particle spacing (Å)", "Spheres, annotations and membranes: distance between particles on a "
                                               "surface, about one particle per spacing squared (RELION's tutorial: "
                                               "60 Å)."),
        "surfaces": B("Surfaces", "On membranes: a Segment membranes job (each membrane label is meshed and sampled) "
                                  "or a hand-picking job (its drawn surfaces, spheres and ellipsoids).",
                      job_types=("MembraneSegment", "TomoHandPick")),
        "membrane_side": B("Side", "On membranes: the face the particles sit on. Out: outside a closed vesicle (for "
                                   "drawn surfaces: the side you clicked; spheres and ellipsoids: outside). In: inside "
                                   "it. An open membrane (a sheet, a vesicle cut by the tomogram's edge or the missing "
                                   "wedge) has no inside: both its faces count as out, and In places nothing on it.",
                           choices=[["out", "Out"], ["in", "In"], ["both", "Both"]]),
        "membrane_offset_a": B("Distance from the membrane (Å)", "On membranes: the particles' centres this far from "
                                                                 "the membrane's face along its normal (for a protein "
                                                                 "standing on the membrane: about half its height)."),
        "membrane_labels": F("Membrane labels", "On membranes, from a Segment membranes job: only these labels (their "
                                                "numbers in its table, separated by commas). Empty: every membrane.",
                             section="On membranes"),
        "star": B("RELION file", "RELION particles: a particles.star or optimisation_set.star. Annotations: the "
                                 "folder of *_spheres.star files (or one)."),
        "apply_offsets": F("Apply refined offsets", "RELION particles: add their refined origins to the coordinates.",
                           section="RELION"),
        "trajectories": F("Trajectory set", "RELION particles: a motion.star of RELION's Polish (per-particle "
                                            "motion over the tilts), applied to where every image is cut. Empty: the "
                                            "one the optimisation set names; none: without.", section="RELION"),
        "surface": F("On the membranes of", "Template matching: search only near the vesicles of this spheres pick "
                                            "(its job number): for membrane proteins.", section="On membranes"),
        "surface_min_a": F("Lowest height (Å)", "On membranes: the template's centre at least this far outside the "
                                                "fitted membrane.", section="On membranes"),
        "surface_max_a": F("Highest height (Å)", "On membranes: ... and at most this far.", section="On membranes"),
        "normal_cone_deg": F("Axis within (°) of the normal", "On membranes: the template's z axis (its symmetry "
                                                              "axis) at most this far from the membrane normal. 0: "
                                                              "any orientation.", section="On membranes"),
        "normal_sign": F("Axis direction", "On membranes: the template's z axis pointing away from the membrane (+1), "
                                           "towards it (-1), or either (0).", section="On membranes"),
        "local_norm": F("Score per vesicle", "On membranes: each score against the other positions on its own vesicle "
                                             "(membranes raise every correlation near them).", section="On membranes"),
        "tm_statistics": F("Threshold from the search size", "Template matching: the threshold that expects about "
                           "one false pick per search (pytom-match-pick: the score's spread over every rotation and "
                           "voxel, and how many were tried).", section="Template statistics"),
        "fp_ratio": F("Expected false picks", "Template matching with the threshold from the search size: false picks "
                      "expected per tomogram. Higher keeps more.", section="Template statistics"),
        "tomogram": B("Pick in", "The tomograms as reconstructed, or their copies made by the newest finished "
                      "Denoise job (Noise2Noise) or Fill the missing wedge job of the input (template, blob, spheres "
                      "and filament picking). A Denoise or Fill the missing wedge job chosen as the input sets this "
                      "to its own copies. Only the positions come from the copy: Extract tilt stacks cuts the "
                      "particles from the tilt images.",
                      choices=[["raw", "Reconstructed tomograms"], ["denoised", "Denoised copies"],
                               ["wedge_filled", "Wedge-filled copies"]]),
        "cutoff": F("Cut-off rule", "Template matching without a threshold: from the search size (every voxel and "
                    "rotation an independent trial), or from the same search on a phase-randomised copy of the "
                    "tomogram, which measures how many independent trials there are (twice the time). Automatic: the "
                    "copy for denoised, wedge-filled tomograms and those made with the SIRT-approximating filter, whose noise is smooth, so the search-size "
                    "rule keeps almost nothing; on other tomograms the copy in place of the search size (it is never "
                    "stricter), while an exhaustive search keeps its candidate-noise threshold.",
                    section="Template statistics",
                    choices=[["auto", "Automatic"], ["erfc", "From the search size"],
                             ["null", "From a phase-randomised copy"]]),
        "null_rule": F("Cut-off from the copy", "Template matching with the cut-off from a phase-randomised copy: a "
                       "fixed number of expected false picks per tomogram (Expected false picks), or a false "
                       "discovery rate: per tomogram the lowest cut-off at which the copy's expected false picks "
                       "are at most the given share of the candidates above it, so a tomogram with many particles "
                       "keeps more of them. The rate rule never keeps fewer picks than the count rule.",
                       section="Template statistics",
                       choices=[["count", "Expected false picks per tomogram"], ["fdr", "False discovery rate"]]),
        "null_fdr_q": F("False discovery rate", "Template matching, cut-off from the copy by rate: the share of the "
                        "picks expected to be false, measured against the phase-randomised copy. The copy has no "
                        "membranes, gold or ice edges, so the real share is higher.", section="Template statistics"),
        "tophat": F("Peak shape filter", "Template matching: also require a sharp peak (the tophat transform of the "
                    "score map above its own noise cut-off). Removes broad high scores on membranes and edges.",
                    section="Template statistics"),
        "phase_random_template": F("Subtract a scrambled template's scores", "Template matching: also match a "
                                   "phase-randomised copy of the template (same power spectrum) and subtract its "
                                   "scores. The copy is spread over the template's box, not shaped like a particle "
                                   "of its size, so this does not remove what another object of that size scores "
                                   "(the specificity check reports it). Twice as slow.", section="Template statistics"),
        "hand_check": F("Check the hand", "Template matching: also match the reference's mirror image and compare "
                        "the two at the best sites. Particles that match the mirror clearly better mean the tomogram "
                        "is mirrored (the wrong hand), which the defocus gradient cannot detect when a tilt stack was "
                        "stored mirrored; the job then warns and changes nothing. One more search per tomogram.",
                        section="Template statistics"),
        "specificity": F("Check the template's specificity", "Template matching: score control templates at the "
                         "picks - scrambled copies of the template (its size, radial density profile and power "
                         "spectrum, no shape), its mirror image and an optional decoy - each at its own best pose, in "
                         "the frequencies above the search's low-pass. Warns when the template does not beat them by "
                         "more than their own spread: the picks are then dense objects of the template's size, not "
                         "necessarily the particle. Drops nothing. Needs reconstructed tomograms whose voxel is about "
                         "a third of the low-pass or finer, so matching on binned tomograms (pick_apix): at the "
                         "tomogram's own voxel with the default low-pass it reports not assessed.",
                         section="Template statistics"),
        "specificity_decoy": F("Decoy map (specificity)", "Template matching with the specificity check: another "
                               "complex of about the particle's size (.mrc, same contrast convention as the "
                               "reference) scored as one more control.", section="Template statistics"),
        "null_tomogram": F("Control: scrambled tomograms", "Template matching and filaments: each tomogram is "
                           "phase-randomised first (the same power spectrum and missing wedge, no particles), so "
                           "every pick is a false one. Run it beside the real search to see how many picks noise "
                           "alone gives.",
                           section="Template statistics"),
        "filament_width_a": B("Filament width (Å)", "Filaments: the filament's diameter (actin about 70 Å, a "
                              "microtubule about 250 Å). The tomogram is binned to a sixth of it for tracing unless a "
                              "matching voxel size is given."),
        "filament_step_a": F("Segment spacing (Å)", "Filaments: distance between segments along a filament. 0: half "
                             "the width. The helical rise or a multiple of it when it is known.", section="Filaments"),
        "filament_bend_deg": F("Largest bend (°)", "Filaments: the most a filament turns over one width.",
                               section="Filaments"),
        "filament_min_length_a": F("Shortest filament (Å)", "Filaments: shorter traces are dropped. 0: three widths.",
                                   section="Filaments"),
        "filament_max_elevation_deg": F("Steepest filament (°)", "Filaments: traces steeper than this out of the "
                                        "specimen plane are dropped - the missing wedge stretches noise and density "
                                        "along the beam, which reads as short filaments along z. 90: none dropped.",
                                        section="Filaments"),
        "filament_bundles": F("Dense bundles", "Filaments: keep filaments stacked along z in dense bundles (stress "
                              "fibres, filopodia), which the missing wedge merges into what looks like a membrane, and "
                              "start traces from weaker evidence. Membranes standing across the specimen plane (the "
                              "sides of vesicles) are then traced as filaments too, and the automatic threshold is too "
                              "strict: set the threshold by looking at the picks. Not used by Filaments, learned.",
                              section="Filaments"),
        "filament_sheet_test": F("Sheet test", "Filaments: the test that drops traces lying on a sheet (a membrane). "
                                 "auto: within the specimen plane with Dense bundles, else in every direction; plane: "
                                 "keeps flat tubes lying side by side under others in a thick specimen, which the "
                                 "missing wedge joins along z - membranes lying flat are still dropped, but membranes "
                                 "standing across the plane (the sides of vesicles) pass; off: no test (membranes are "
                                 "traced too). The specimen plane is the tomogram's xy plane and the plane test moves "
                                 "at most 40° out of it: a lamella tilted further needs a tomogram turned onto it first. "
                                 "Not used by Filaments, learned.",
                                 section="Filaments", choices=[["auto", "Auto"], ["full", "Every direction"],
                                                               ["plane", "In the specimen plane"], ["off", "Off"]]),
        "filament_seed_z": F("Seed evidence (z)", "Filaments: traces start where the filament's evidence reaches this z "
                             "on both sides. 0: 5, or 3 with Dense bundles; otherwise at least 2.5, where a trace "
                             "stops. Lower seeds start more traces; the automatic threshold still keeps only "
                             "filaments whose median z is at least 4. Not used by Filaments, learned.",
                             section="Filaments"),
        "positives": B("Picks to learn from", "Learned: the job holding your trusted picks (its number): a Pick by hand in "
                       "tomograms job, RELION picks imported with Pick in tomograms, or a subtomogram refinement. A "
                       "RELION particles.star "
                       "works too. A few hundred on two to four tomograms is enough. Pretrained: optional - picks "
                       "to fine-tune the network on (a few dozen); without them it picks as it is. Filaments, "
                       "learned: the jobs "
                       "holding filaments you trust (numbers, separated by commas): a filament pick, a hand-picking "
                       "job with drawn filaments, or a subtomogram refinement of filament segments (the filaments "
                       "that refined well)."),
        "filament_left_out": F("Filaments left out of training", "Filaments, learned: filaments that are neither "
                               "trusted nor background. Automatic: every filament the automatic tracer found (also "
                               "those under its threshold) in the job the trusted filaments come from, except where it "
                               "runs along a trusted one. Left unlabelled instead, they teach the network that the "
                               "filaments nobody marked are background. None, or job numbers.", section="Learning"),
        "filament_label_score": F("Trusted filament score", "Filaments, learned: only trusted filaments whose median "
                                  "segment score (a refinement's fit, the tracer's score) is at least this are learned "
                                  "from; the others are left out. Empty: every kept filament.", section="Learning"),
        "filament_label_min_segments": F("Fewest segments", "Filaments, learned: trusted filaments with fewer kept "
                                         "segments are left out of training (filaments drawn by hand are kept "
                                         "however short).", section="Learning"),
        "filament_prior": F("Unmarked filament share", "Filaments, learned: how many filaments nobody traced or "
                            "marked there are, as a multiple of the trusted ones (the network's prior for the "
                            "unlabelled voxels). 0: 0.15 when the tracer's filaments are left out, 1.5 without them.",
                            section="Learning"),
        "filament_arrays": F("Packed arrays", "Filaments, learned: tubes packed side by side in arrays (0.8 to 1.4 "
                             "widths apart; closer than one width only when the width is set below the tubes' outer "
                             "diameter). Each filament's direction is read at 0.4 of the width on the network's map, "
                             "and a weaker parallel neighbour at least 0.75 widths away is kept as a filament of its "
                             "own (judged by its own score at the threshold) when a third parallel filament lies beyond "
                             "it at the same spacing (within 25 %), instead of being dropped as a side lobe. Two "
                             "unequal walls of a single hollow tube stay one filament when the weaker wall's median "
                             "probability is under 0.6 of the stronger wall's and nothing parallel lies beyond it at "
                             "the walls' spacing; walls of more nearly equal strength are two filaments either way. "
                             "Off: the rules of jobs made before this setting.",
                             section="Filaments"),
        # (measured on ribosomes in two tomograms: F1 at the held-out threshold -0.13 to +0.16 across runs)
        "negatives": F("Rejected candidates to avoid", "Learned: a hand-picking job (its number) whose rejected "
                       "candidates are certain background (Filaments, learned from yours: one or more such jobs, "
                       "comma-separated). The network is taught that they are not particles (meant "
                       "for look-alikes such as gold, membrane edges or ice). Its effect varies between data sets, so "
                       "it is off by default.",
                       section="Learning"),
        "network": F("Reuse the network of", "Learned (and filaments, learned): pick with the network an earlier learned pick trained (its job "
                     "number) instead of training a new one. Pretrained: the network an earlier pretrained pick "
                     "fine-tuned on positives.", section="Learning"),
        "pretrained_class": B("Particle class", "Pretrained: the network's heatmap to pick from. Generic: any "
                              "particle of the diameter given. In tests on cellular tomograms it was not trained on, "
                              "the generic class found ribosomes well (F1 0.55-0.60 on two of three sets at the best "
                              "threshold, a pick matched when boxes of the diameter overlap with IoU above 0.6; close "
                              "to TomoTwin with five references), but few or none of smaller proteins or of proteins "
                              "it was not trained on, and its centres can be off by about a quarter of the "
                              "diameter. Its automatic threshold picks generously (keep the particles, then sort "
                              "them by classification). The named classes are those it was trained on; on a public "
                              "challenge's test set it scored below the leading entries, mostly on two of the "
                              "medium-sized classes.",   # (the CZII challenge: beta-galactosidase and thyroglobulin)
                              choices=[["generic", "Generic (any particle of the diameter)"],
                                       ["ribosome", "Ribosome"], ["apo-ferritin", "Apo-ferritin"],
                                       ["beta-amylase", "Beta-amylase"],
                                       ["beta-galactosidase", "Beta-galactosidase"],
                                       ["thyroglobulin", "Thyroglobulin"],
                                       ["virus-like-particle", "Virus-like particle"], ["groel", "GroEL"]]),
        "train_series": F("Train on these tomograms", "Learned (and filaments, learned): only these tilt series' picks are learned from. Empty: "
                          "every tomogram with picks.", section="Learning"),
        "steps": F("Training steps", "Learned (and filaments, learned): how long the network trains (each step: 8 crops of 64 voxels a "
                   "side). About 3 minutes per 1,000 steps on a recent GPU.", section="Learning"),
        "finetune_steps": F("Fine-tuning steps", "Pretrained with positives: how long the network is trained further "
                            "on them. On in-cell ribosomes, fine-tuning on 30 picks did not help (F1 at the best "
                            "threshold, picks within 135 Å: 0.51 against 0.54 without), and 300 picks lowered it on "
                            "one of three test sets (0.86 to 0.75) and left the other two within 0.02.",
                            section="Learning"),
        "pretrained_threshold": F("Automatic threshold", "Pretrained: auto takes the shipped network's threshold "
                                  "for the class (measured on validation tomograms, set to find most particles: "
                                  "pick generously, then sort the picks by classification) when nothing is "
                                  "fine-tuned (a class without such a threshold: the false discovery rate), and the held-out rule when "
                                  "it is. A false discovery rate against "
                                  "scrambled copies keeps too few picks on the generic class.",
                                  section="Learning",
                                  choices=[["auto", "Auto"], ["validation", "The network's validation threshold"],
                                           ["fdr", "False discovery rate"],
                                           ["heldout", "Keep 95 % of held-back picks (fine-tuned)"]]),
        "loss": F("Training loss", "Learned: focal (CenterNet's, the default) or a weighted squared error.",
                  section="Learning", choices=[["focal", "Focal (CenterNet)"], ["mse", "Weighted squared error"]]),
        "expected_factor": F("Particles per picked one", "Learned (and pretrained, fine-tuned on positives): how many particles each training tomogram holds "
                             "per particle you picked (2: you picked half of them). The rest is learned as unlabelled, "
                             "not as background. 1: you picked every particle.", section="Learning"),
        "expected": F("Particles per tomogram", "Learned: roughly how many particles one training tomogram holds "
                      "(count them in a few slices). Better than the factor when you picked a small share of them. "
                      "0: the factor above.", section="Learning"),
        "threshold_rule": F("Automatic threshold", "Learned (and filaments, learned, per filament): a false discovery rate against the network on scrambled "
                            "copies of the tomograms, or keep 95 % of the picks held back from training (more "
                            "particles found, many more false picks).",
                            section="Learning", choices=[["fdr", "False discovery rate"],
                                                         ["heldout", "Keep 95 % of held-back picks"]]),
        "fdr_q": F("False discovery rate", "Learned with the false discovery rate threshold: the share of false picks "
                   "allowed, counted against phase-randomised tomograms - they have no membranes, gold or ice, so "
                   "the real share can be higher.", section="Learning"),
        "membranes": F("Membranes", "Learned, for membrane proteins: give the network the distance to membranes too - "
                       "a spheres pick (its job number) or a membrane segmentation (.mrc, or a folder with one per "
                       "tomogram).", section="Learning"),
        "seed": SEED,
        "exclude_series": TOMO_EXCLUDE_SERIES,
        "gpus": GPUS_SHARED(),
    })

TYPES["DownloadCZPortal"] = dict(
    name="Download from the CryoET Data Portal",
    blurb="Fetches runs of a CryoET Data Portal dataset into the project: each run's tomogram, its tilt series on "
          "request, and its annotations - points and oriented points become picks in that tomogram, segmentation "
          "masks become label volumes beside it. Each item's licence and citation are kept with the download.",
    needs="The dataset's id on cryoetdataportal.czscience.com (for example 10000) and an internet connection.",
    typical="Known-answer tests and training labels: then Crop subtomograms and Subtomogram averaging (3D) on the "
            "annotated particles, or Import tilt series on the fetched tilt series.",
    inputs={},
    fields={
        "dataset": B("Dataset", "The portal's dataset id (for example 10000)."),
        "runs": B("Runs", "Runs of the dataset to fetch, by name or id. Empty: the first runs by name "
                          "(Number of runs)."),
        "max_runs": B("Number of runs", "How many runs are fetched when none are named."),
        "tomogram": F("Tomograms", "Fetch each run's tomogram (MRC).", section="What"),
        "voxel_spacing": F("Voxel size (Å)", "The tomogram's voxel size (the nearest one is taken). 0: the "
                                            "portal-standard one among the reconstructions of the kind chosen in "
                                            "Reconstruction, else the finest of them.", section="What"),
        "processing": F("Reconstruction", "Which kind of reconstruction is fetched; only that kind is considered: "
                                          "with raw (the default) a run whose only tomogram, or only portal-standard "
                                          "one, is denoised gets no tomogram or a raw one that is not portal-standard. "
                                          "any: every kind, the portal-standard one first.", section="What",
                        choices=[["raw", "raw"], ["denoised", "denoised"], ["filtered", "filtered"], ["any", "any"]]),
        "tiltseries": F("Tilt series", "Also fetch each run's tilt series (an MRC stack and its tilt angles).",
                        section="What"),
        "annotations": B("Annotations", "Annotated objects to fetch, as parts of their names separated by commas "
                                        "(ribosome, membrane); all; none. Points become picks, segmentation masks "
                                        "label volumes."),
        "ground_truth_only": F("Ground truth only", "Only annotations the portal marks as ground truth.",
                               section="What"),
        "accept_licence": F("Accept other licences", "Fetch items whose metadata names a licence that is not an open "
                                                     "one (portal data are CC0 1.0).", section="Licence"),
        "max_gb": F("Largest download (GB)", "A selection larger than this is refused.", section="What"),
    })

TYPES["TomoImportDynamo"] = dict(
    name="Import from Dynamo",
    blurb="Reads a Dynamo particle table (.tbl) and its tomogram list (.doc or .vll) as picks in 3D: each particle's "
          "refined centre and orientation, its tomogram, class, score and missing-wedge columns. Only the tomograms' "
          "headers are read, except for the content check of a tomogram from outside the project linked to a tilt "
          "series (Link check: content), which reads both volumes once, binned. A table made at another pixel size "
          "than its tomograms is rescaled; a tomogram whose y "
          "and z axes are swapped relative to the table is refused.",
    needs="A Dynamo table and the tomogram list it refers to (the tomograms themselves must be on this computer).",
    typical="To continue a Dynamo project in Celeris; with tomograms named after the tilt series of a Reconstruct "
            "tomograms job, the positions go into those series' frames.",
    inputs={},
    fields={
        "table": B("Dynamo table", "The particle table (.tbl): positions (columns 24-26 plus the shifts in 4-6), "
                                   "Euler angles (7-9) and the tomogram index (20)."),
        "tomograms": B("Tomogram list", "The tomogram list the table's tomogram indices refer to: a .doc file (index "
                                        "and path per line), a .vll file (one tomogram per line, numbered from 1), or "
                                        "a catalogue folder holding one. Relative paths are read from the list's "
                                        "folder, then from the table's."),
        "apix": B("Table pixel size (Å)", "The pixel size of the table's positions. 0: column 36 of the table, else "
                                          "the .vll's apix, else the tomogram's header. Positions are rescaled to the "
                                          "tomograms' pixel size."),
        "tomogram_apix": F("Tomogram pixel size (Å)", "The tomograms' pixel size; set, it wins over the "
                                                     "tomograms' headers (one that differs is named in a warning). 0: "
                                                     "the header's (none: 0 or 1.0 Å, every .em file); a tomogram with neither is assumed to be at the "
                                                     "table's pixel size, and the job says so.", section="Tomograms"),
        "series": F("Tilt series of", "A Reconstruct tomograms job whose tilt-series names are the tomograms' file "
                                      "names: their positions go into the series' frame (needed to cut tilt stacks "
                                      "from them). A tomogram a Reconstruct tomograms job wrote keeps that job's own "
                                      "frame; any other file is mapped corner to corner and must be the series' "
                                      "tomogram or a copy binned from its corner (IMOD binvol), by its sizes and its "
                                      "content. 0: none, each tomogram's own frame.", section="Tomograms",
                    job_types=("TomoReconstruct",)),
        "link_check": F("Link check", "For a linked tomogram from outside the project. content: its content must "
                                      "match the series' tomogram (not mirrored, not exchanged, not offset), else the "
                                      "job refuses. header: only its sizes; a failed comparison is a warning - for a "
                                      "tomogram known to be the series' that compares badly (denoised, missing-wedge "
                                      "corrected, a lamella of very low contrast).", section="Tomograms",
                        choices=[["content", "Content"], ["header", "Header only"]]),
        "only_aligned": F("Only aligned particles", "Leave out rows whose column 2 (aligned) is 0.",
                          section="Particles"),
    },
)
TYPES["TomoCropSubvolumes"] = dict(
    name="Crop subtomograms",
    blurb="Cuts a cube out of the tomogram around every pick (no interpolation: the voxel nearest to the particle's "
          "centre becomes the cube's centre, the remaining fraction of a voxel is kept as the starting shift) and "
          "records each particle's missing wedge: Dynamo's tilt ranges for an imported Dynamo table, the measured "
          "tilts of the tilt series otherwise. Particles closer to a tomogram edge than half a box are skipped and "
          "counted.",
    needs="Picks with a tomogram: an Import from Dynamo job, a Pick in tomograms or Pick by hand in tomograms job, a "
          "CryoET Data Portal download, or a subtomogram refinement or averaging.",
    typical="Before 3D alignment and averaging of subtomograms (Subtomogram averaging, or Dynamo). Box about 1.5 to 2 times the particle; "
            "bin 2 or 4 for a first alignment of large particles.",
    inputs={"picks": dict(label="Picks", help="An Import from Dynamo job (its tomograms and wedges), a Pick in "
                                              "tomograms or Pick by hand in tomograms job, a CryoET Data Portal "
                                              "download, or a subtomogram refinement (the refined positions and "
                                              "poses; the tomogram of their tilt series).")},
    fields={
        "box_px": B("Box (voxels)", "Side of the subtomogram after binning. Particles within half a box of a "
                                     "tomogram edge (box x bin tomogram voxels) are skipped."),
        "bin": B("Binning", "Each cube is cut box x bin tomogram voxels wide and Fourier-cropped to the box: the "
                            "voxel size becomes the tomogram's x bin."),
        "invert": F("Invert contrast", "Turn the sign of the values (dense matter is dark in a tomogram).",
                    section="Values"),
        "normalise": F("Normalise", "Zero mean and unit standard deviation in the box-edge shell (the voxels "
                                    "within max(2, box / 16) of a face). Off: only each cube's mean is removed.",
                       section="Values"),
        "gpus": GPUS(multi=False),
    },
)
TYPES["TomoExportWarp"] = dict(
    name="Export to Warp / M",
    blurb="Writes picks or refined particles of aligned tilt series as a Warp / WarpTools project for M: each tilt "
          "series' metadata (.xml and .tomostar: tilt angles, tilt axis, shifts, dose, defocus), links to the tilt "
          "images where Warp reads them, the processing settings M's tools read, and a particles.star with "
          "positions and orientations in Warp's frame.",
    needs="Picks or a subtomogram refinement of aligned tilt series.",
    typical="To refine the particles and the tilt series further in M (Tegunov et al. 2021).",
    inputs={"picks": I("Particles", "Picks (Pick in tomograms, Pick by hand) or refined particles (Subtomogram "
                                    "refinement) of aligned tilt series.")},
    fields={
        "apix": B("Coordinate pixel size (Å)", "Pixel size of the coordinates in particles.star. 0: the tilt "
                                               "images'."),
        "thickness_a": B("Tomogram thickness (Å)", "Thickness of the volume Warp places the particles in. 0: each "
                                                   "series' reconstructed tomogram's, else 3000 Å."),
        "link_images": F("Link the tilt images", "Link (or copy, where links are not possible) the tilt images into "
                                                 "warp_frameseries/average, where Warp reads them. Off: only the "
                                                 "metadata.", section="Files"),
    })

TYPES["TomoExportDynamo"] = dict(
    name="Export to Dynamo",
    blurb="Writes the picks and poses of a tomography job as a Dynamo particle table (particles.tbl) with its "
          "tomogram list (tomograms.doc), and the average and its mask as .em files when the job holds a map. "
          "With a data folder, every particle is cut from its tomogram as particle_<tag>.em with a crop.tbl, ready "
          "for dynamo_average and the Dynamo GUI. For an Import from Dynamo job (or a refinement of one) the table's "
          "other columns - user columns and complex entries included - are written back, and a position or pose "
          "that was not changed is written exactly as it was imported.",
    needs="A Pick in tomograms, Pick by hand in tomograms, Subtomogram refinement, Import from Dynamo, CryoET Data "
          "Portal download or subtomogram averaging job.",
    typical="To continue in Dynamo from a Celeris refinement, or to give Dynamo the picks of a Celeris pick.",
    inputs={"picks": I("Picks", "The picks and poses to write: a Pick in tomograms, Pick by hand in tomograms, "
                                "Subtomogram refinement, Import from Dynamo, CryoET Data Portal download or subtomogram "
                                "averaging job.")},
    fields={
        "particles": B("Write the data folder", "Also cut every particle from its tomogram: data/particle_<tag>.em "
                                                 "and crop.tbl (the table of exactly the particles cut; one whose box "
                                                 "leaves its tomogram is left out of both). Needs the table's pixel "
                                                 "size to be a whole multiple of the tomograms'."),
        "apix": F("Table pixel size (Å)", "The pixel size of the table's positions (and the data folder). 0: each "
                                          "tomogram's. A whole multiple of the tomogram's pixel size writes a table "
                                          "of binned tomograms with Fourier-binned cubes; the average of a refinement "
                                          "done at binning 2 matches at twice the tomograms' pixel size.",
                  section="Table"),
        "box_px": F("Data folder box (voxels)", "The cube's side at the table's pixel size. 0: the size of the "
                                                "input's map in Å, at that pixel size.", section="Table"),
    },
)
TYPES["SubtomoRefine"] = dict(
    name="Subtomogram averaging (3D)",
    blurb="Aligns 3D subtomograms to a reference and averages them, in rounds of iterations as in Dynamo: each round "
          "searches orientations in a cone and an in-plane range at a given sampling, refines the best one at finer "
          "levels, and searches shifts within a limit; the correlation is restricted to the Fourier components both "
          "the particle and the reference have measured (each particle's missing wedge). Each half set is aligned "
          "only to its own half's average, and the low-pass follows the half-map FSC from one iteration to the next.",
    needs="Subtomograms: a Crop subtomograms job (from an Import from Dynamo job, Pick in tomograms, Pick by hand in "
          "tomograms, a CryoET Data Portal download, a subtomogram refinement or an earlier subtomogram averaging).",
    typical="After Crop subtomograms. From imported Dynamo poses, one local round (cone and in-plane range 10-30 "
            "degrees); from picks without orientations, a global round (360 degrees) first, then local rounds. "
            "Next: Extract tilt stacks at the refined poses for refinement in the tilt images.",
    inputs={"subvolumes": I("Subtomograms", "A Crop subtomograms job: the 3D subtomograms, their missing wedges and "
                                            "starting poses."),
            "reference": I("Starting reference", "A map job (or a class of one). Empty: each half set starts from its "
                                                 "own average at the input poses (the usual start from imported or "
                                                 "refined poses).")},
    fields={
        "rounds": dict(B("Rounds", "One entry per round, in order (JSON): cone_range / cone_sampling and "
                                   "inplane_range / inplane_sampling (degrees; range 360 = a global search), refine "
                                   "(finer levels about the best orientation) and refine_factor, lowpass_a (Å; 0 = "
                                   "automatic from the FSC) and highpass_a, shift_limit_px (voxels, or \"auto\": the "
                                   "particle's radius from the job's mask, else from the starting map; the default "
                                   "of the global round) with "
                                   "shift_modus (0 none, 1 about the box centre, 2 about the previous position), "
                                   "separation_px and iterations."), multiline=True, rows=8),
        "sym": SYM(),
        "reference_class": F("Reference class", "When the reference job has several classes or models: the one both "
                                                "half sets start from (0: its main map).", section="Start"),
        "reference_map": F("Reference map file", "Start from this .mrc map instead of a reference job's (low-passed "
                                                 "to 40 Å, resampled to the subtomograms' grid).", section="Start"),
        "mask": F("Alignment mask", "auto: a soft sphere of 3/8 of the box in radius. Or a Create mask job (or an "
                                    ".mrc file) on the reference's frame, resampled to the subtomograms' grid.",
                  section="Alignment", free=True, choices=[["auto", "Soft sphere"]], job_types=("MaskCreate",)),
        "gold_standard": F("Gold standard", "Each half set aligned only to its own half's average, so their FSC is "
                                            "an independent measure. Off: both against the joint average (Dynamo's "
                                            "default); the FSC then overstates the resolution.", section="Alignment"),
        "join_halves_a": F("Join the halves coarser than (Å)", "Gold standard: both half sets' references share their "
                                                              "average at resolutions coarser than this (for example "
                                                              "40 Å), so the halves stay in one frame. Use it when the "
                                                              "start has no features along a free direction, such as a "
                                                              "filament's average at picks of unknown phase. One reference "
                                                              "(nref 1) only. 0: never.",
                           section="Alignment"),
        "fsc_threshold": F("FSC threshold", "Threshold of the resolution that sets the automatic low-pass and is "
                                            "reported each iteration (0.143 for half sets).", section="Alignment"),
        "pushback_a": F("Low-pass push (Å)", "The automatic low-pass sits at the FSC resolution minus this: positive "
                                             "aligns at finer detail than the FSC supports (Dynamo's pushback), "
                                             "negative stays coarser.", section="Alignment"),
        "separation_px": F("Separation (px)", "Of particles closer than this in a tomogram only the one with the "
                                              "higher score is averaged (a round's own separation_px wins). 0: all, except "
                                              "an \"auto\" round followed by another, which separates at 0.3 x "
                                              "the particle's diameter.",
                           section="Alignment"),
        "oversample": F("Average oversampling", "Each subtomogram is turned into the reference frame on a grid this "
                                                "many times finer (2: less damping of the highest frequencies, 8 "
                                                "times the memory per particle).", section="Performance"),
        "nref": F("References", "1: one reference per half set. More: multireference alignment - each half set "
                                "keeps this many references, every particle is aligned against all of its half's, and "
                                "each class map is averaged from its particles (Dynamo's nref).", section="Classes"),
        "swap": F("Swap", "Each iteration every particle goes to the reference it scores best against (a "
                          "classification). Off: each particle stays in its starting class.", section="Classes"),
        "check_halves": F("Check the classes on the half sets", "Correlates the class differences of the two half "
                                                               "sets' own classifications: classes of one population "
                                                               "split by noise are not repeated (r near 0).",
                          section="Classes"),
        "seed": F("Seed", "The random split of each half set into the starting classes (a table whose Dynamo class "
                          "column holds exactly 1 to References starts from it instead).", section="Classes"),
        "ctf_model": F("CTF model", "How the tomograms were made. off: the missing wedge alone (Dynamo's way). raw: "
                                    "tomograms of the tilt images as recorded, not CTF-corrected (e.g. weighted "
                                    "back-projection in IMOD or AreTomo) - each particle's 3D CTF at its depth filters "
                                    "the template and the averages are Wiener averages. flipped: tomograms of "
                                    "phase-flipped tilts (|CTF|). Not guessed.", section="CTF",
                       choices=[["off", "Off (wedge only)"], ["raw", "Raw (not CTF-corrected)"],
                                ["flipped", "Flipped (phase-flipped tilts)"]]),
        "defocus_um": F("Defocus (µm)", "Without a tilt series with CTF fits: one value for every tomogram, one per "
                                        "tomogram in the order of their numbers, or tomogram:value pairs.",
                        section="CTF"),
        "ctf_file": F("Per-tilt CTF file", "Text lines \"tomogram tilt_deg defocus_um [pre_exposure_e]\"; a tilt "
                                           "θ is Ry(θ), beam (−sin θ, 0, cos θ): Dynamo's ytilt sign (a range "
                                           "mirrored against the table's wedge is warned about). Used before "
                                           "Defocus.", section="CTF"),
        "tilt_step_deg": F("Tilt step (deg)", "With Defocus and no tilt series: the tilts over the wedge's range.",
                           section="CTF"),
        "dose_per_tilt_e": F("Dose per tilt (e⁻/Å²)", "With Defocus and no tilt series: accumulated in a "
                                                     "dose-symmetric order; 0: no dose weighting.", section="CTF"),
        "kv": F("Voltage (kV)", "For Defocus and the CTF file.", section="CTF"),
        "cs_mm": F("Cs (mm)", "For Defocus and the CTF file.", section="CTF"),
        "amp_contrast": F("Amplitude contrast", "For Defocus and the CTF file.", section="CTF"),
        "gpus": GPUS(multi=False),
    },
)
TYPES["TomoExtract"] = dict(
    name="Extract tilt stacks",
    blurb="Cuts every particle out of every tilt image it is seen in, at its projected position, with the CTF at "
          "its own depth and the dose weight of each tilt: one 2D stack per particle, RELION 5's format.",
    needs="Picks from Pick in tomograms or Pick by hand in tomograms (and their tilt series with CTF and alignment), "
          "or refined particles.",
    typical="After Pick in tomograms; RELION 5 can refine from the job's relion/ folder as it is.",
    inputs={"picks": I("Picks", "A Pick in tomograms or Pick by hand in tomograms job, an Import from Dynamo job "
                                "linked to tilt series, a Reconstruct subtomograms or Subtomogram averaging (3D) job, "
                                "or a Subtomogram refinement (cut again at its refined "
                                "positions and orientations, e.g. at a finer binning), or a selection of 2D classes of "
                                "tilt-stack particles (only those particles' picks)."),
            "tilts": I("Tilt series", "Tilt series to cut from (e.g. a newer alignment, or a Tilt CTF refinement / "
                                      "Tilt alignment polishing). Empty: the picks' own.")},
    fields={
        "bin": B("Binning", "Output pixel = binning x the tilt images' pixel (RELION's tutorial: 6, then 2, then 1)."),
        "box": B("Box (binned pixels)", "Area cut and CTF-multiplied; large enough for the CTF's spread at the tilts' "
                                        "defocus (RELION's tutorial: 192 at binning 6)."),
        "crop": B("Output size (binned pixels)", "Images are cropped to this after the CTF (0: the box)."),
        "max_dose": B("Highest dose (e⁻/Å²)", "Tilts with more pre-exposure are left out (0: all)."),
        "min_frames": F("Fewest tilts", "Particles seen in fewer tilts (near the edges) are dropped.", section="Tilts"),
        "premultiply_ctf": F("Multiply by the CTF", "Multiply each tilt image by its CTF x dose weight, as RELION 5's "
                                                    "stacks are.", section="CTF"),
        "ctf": F("CTF in the weight", "Fitted: each tilt's fitted CTF (RELION's; default). Phase flip: only the "
                                      "CTF's sign. None: the dose weight alone. Flip and none test whether a "
                                      "resolution limit comes from the CTF; their maps are not CTF-corrected, and "
                                      "Tilt CTF refinement / polishing and 2D classification refuse them.",
                 section="CTF", choices=[["fitted", "Fitted CTF"], ["flip", "Phase flip"], ["none", "None"]]),
        "hand": F("Defocus hand", "How defocus changes with depth in the tilted sample (defocus = fitted + hand x "
                                  "depth). Auto: each tilt series' own (RELION's -1). +1 / -1 override it, to test "
                                  "the hand.", section="CTF",
                  choices=[["auto", "Auto (the tilt series')"], ["+1", "+1"], ["-1", "-1"]]),
        "invert": F("White particles", "Invert the contrast (RELION's default).", section="CTF"),
        "circle_crop": F("Circular mask", "Soft circle of the output diameter, background mean subtracted (RELION).",
                         section="CTF"),
        "layout": F("Files", "One stack file per particle (RELION 5 reads the job as it is) or one per tilt series "
                             "(far fewer files, Celeris only).", section="Output",
                    choices=[["relion", "One per particle (RELION)"], ["series", "One per tilt series"]]),
        "dtype": F("Precision on disk", "16-bit takes half the disk space.", section="Output", choices=DTYPE_CHOICES),
        "local_shifts": F("Use the refinement's local motion", "When the picks are a Subtomogram refinement with local "
                                                                "motion: cut each tilt image at its own shifted position "
                                                                "(a tilt series' image warp is always used). Also "
                                                                "needed for a Tilt alignment polishing with a warp per "
                                                                "half set, motion or volume warp as Tilts, with Picks = "
                                                                "the refinement it polished or a later refinement of "
                                                                "particles extracted at them: its per-image positions "
                                                                "are applied only then (else a warning).",
                          section="Tilts"),
        "image_shifts": F("Per-image shifts file", "Optional .npz of per-image shifts (uid, tilt_uid, dx_a, dy_a in "
                          "Å) added to each tilt image's cut position, for example another program's local "
                          "deformation model evaluated at these picks. Empty: none. The shifts are recorded with "
                          "the particles (ishift columns) and carried by refinements of this extraction, so do not "
                          "give the same file again when cutting from such a refinement: it would be added twice.",
                          section="Tilts"),
        "include_dropped": F("Cut the left-out particles again", "When the picks are a Subtomogram refinement that "
                                                                 "left its worst-fitting particles out of the map "
                                                                 "(drop_frac): cut those too, at their last poses, so "
                                                                 "the next refinement chooses again from all of them. "
                                                                 "Off: only the particles in its map (each refinement "
                                                                 "with drop_frac then removes more). Duplicates stay out "
                                                                 "either way.", section="Tilts"),
        "erase_gold": F("Erase gold beads", "Off: the recorded tilt images (default: erasing lowered the FSC of "
                                            "averaged particles, whose signal under the disks is lost). As the "
                                            "tomograms: the gold disks erased as in the tomograms the picks were made "
                                            "on (Reconstruct tomograms with Erase gold beads; the same pixels).",
                        section="Tilts", choices=[["off", "Off"], ["auto", "As the tomograms"]]),
        "gpus": GPUS_SHARED(),
    })

TOMO_STACKS = I("Particles", "Tilt-stack particles: an Extract tilt stacks job (the poses it was picked with), a "
                             "Subtomogram refinement / reconstruction (its poses, its extraction's images), or a "
                             "selection of 2D classes of tilt-stack particles (those particles, with the poses of the "
                             "job behind the 2D classification).")

TYPES["TomoReconstructParticle"] = dict(
    name="Reconstruct subtomograms",
    blurb="Builds a map from tilt-stack particles at their poses: every tilt image is put into the 3D spectrum with its "
          "CTF and dose weight, separately for the two half sets, whose agreement (FSC) gives the resolution.",
    needs="Particles from Extract tilt stacks (or a Subtomogram refinement).",
    typical="After Extract tilt stacks, for a first reference; or to see a refinement's poses at another binning.",
    inputs={"stacks": TOMO_STACKS},
    fields={
        "sym": SYM(),
        "max_res_a": F("Highest resolution (Å)", "Reconstruct up to this resolution (0: as fine as the pixel size "
                                                  "allows).", section="Reconstruction"),
        "diameter_a": B("Particle diameter (Å)", "For the soft sphere the half maps are compared in (0: 0.8 x the "
                                                 "box)."),
        "mask": B("Solvent mask", "The mask of the resolution and of the masked map. Automatic: made from the map and "
                                  "widened when it would cut the particle; at a helical refinement's poses, that "
                                  "refinement's tube mask. None: the soft particle sphere. Or a Create mask job "
                                  "number / .mrc path.",
                  choices=[["auto", "Automatic"], ["none", "None (soft sphere only)"]], free=True,
                  job_types=MASK_JOBS),
        "classes": F("Classes", "Particles from a Subtomogram 3D classification: only these classes (1-based); "
                                "empty: all.", section="Particles"),
        "gpus": GPUS(False),
    })

TYPES["TomoRefine3D"] = dict(
    name="Subtomogram refinement",
    blurb="Refines every particle's 3D orientation and position against a map, all its tilt images together, with "
          "two independent half sets (gold standard); the map is rebuilt from the particles every iteration.",
    needs="Particles from Extract tilt stacks (or an earlier Subtomogram refinement); optionally a starting map.",
    typical="After Extract tilt stacks and a first map; then Extract tilt stacks again at a finer binning from this "
            "job's refined positions, and refine again.",
    inputs={"stacks": TOMO_STACKS,
            "reference": I("Reference map", "The map to start from (low-passed to the starting resolution). Empty: "
                                            "the map of the particles at their current poses.")},
    fields={
        "sym": SYM(),
        "classes": F("Classes", "Particles from a Subtomogram 3D classification: only these classes (1-based); "
                                "empty: all.", section="Particles"),
        "n_iter": B("Iterations", "Rounds of pose search and reconstruction; it stops earlier once the poses no longer "
                                  "move at the finest step."),
        "res_start_a": B("Starting resolution (Å)", "The reference is low-passed to this and the first search uses it "
                                                    "(RELION's initial low-pass)."),
        "max_res_a": F("Highest resolution (Å)", "Use the images up to this resolution for the whole run. 0: the "
                                                  "working box set by Working box.", section="Search"),
        "box_mode": F("Working box", "With Highest resolution 0. Automatic: the iterations run on a smaller box "
                                     "whose Nyquist is about half the current resolution (at most the stacks' box), "
                                     "and the last reconstruction, its FSC and the maps are on the stacks' box. "
                                     "Stacks' box: every iteration on the stacks' box (jobs made before the "
                                     "automatic box).", section="Search",
                      choices=[["auto", "Automatic"], ["full", "Stacks' box"]]),
        "step_start_deg": F("First angular step (°)", "The first search step; 0 = from the starting resolution and the diameter.",
                            section="Search"),
        "min_step_deg": F("Finest angular step (°)", "The step halves down to this.", section="Search"),
        "n_local": F("Search width (steps)", "Rotations and positions tried on each side of the current pose, in "
                                             "steps (1: 3 x 3 x 3 of each).", section="Search"),
        "marginalize": F("Pose marginalisation (rotations)", "Each particle's tilt images are inserted at the poses of "
                         "its local search grid weighted by how well each fits (the pose posterior), instead of only at "
                         "the best one: this many rotations of most weight, each with all its positions (27 = the whole "
                         "grid with search width 1). Slower (2.4-2.7 x per iteration with 27); on real data it did not "
                         "keep a good start better than the best grid point. 0: off.", section="Search"),
        "marginal_pose": F("Pose carried on", "With pose marginalisation: the weighted mean of the grid's poses, or "
                           "the best grid point. It is the pose the next iteration searches about and the job "
                           "writes; the posterior's width per particle is written beside it.", section="Search",
                           choices=[["mean", "Posterior mean"], ["map", "Best grid point"]]),
        "diameter_a": B("Particle diameter (Å)", "For the soft sphere around the particle (0: 0.8 x the box)."),
        "mask": F("Solvent mask", "auto: made from the map every iteration once it is finer than 15 Å; none: the soft "
                                  "sphere only; or a Create mask job / .mrc file.", section="Masking",
                  choices=[["auto", "Automatic"], ["none", "Sphere only"]], free=True),
        "sigma_tilt_deg": F("Tilt prior width (°)", "Keeps each particle's tilt near its prior, e.g. the surface "
                                                    "normal of sphere picks (RELION's sigma_tilt). 0: no prior.",
                            section="Search"),
        "sigma_psi_deg": F("Psi prior width (°)", "Keeps each particle's psi near its prior (RELION's sigma_psi). With "
                           "the tilt prior it keeps a filament segment's helical axis along the traced filament "
                           "(filament picks). 0: no prior.", section="Search"),
        "psi_flip": F("Either polarity", "The psi prior also allows psi + 180°: a traced filament's direction has no "
                      "sign. Off: one polarity.", section="Search"),
        "sigma_rot_deg": F("Rot prior width (°)", "Keeps each particle's turn about the map's z axis (rot) near its "
                           "start, so sub-particles of a helical lattice keep their element instead of sliding round "
                           "the tube onto the next. Not used in helical refinements. 0: no prior.", section="Search"),
        "max_offset_a": F("Largest shift (Å)", "Particles move at most this far from where they were extracted (0: no "
                                               "limit). Holds for local motion too: the part of the per-image shifts "
                                               "that is one 3D move goes into the origin only up to this limit.",
                          section="Search"),
        "step_rule": F("Move rule", "Every best: each particle takes the best pose of its search grid, and the step "
                       "halves once fewer than 30 % move. Held-out: each particle's tilt images are split in two by "
                       "dose, the best pose of each half is scored on the other half, and the particle moves only "
                       "when the other half confirms it (a particle with one tilt image keeps its pose); the step "
                       "halves once fewer than 30 % move so. On real data it did not keep a good start.",
                       section="Search",
                       choices=[["moved", "Every best"], ["heldout", "Held-out"]]),
        "heldout_from_a": F("Held-out band from (Å)", "With the held-out rule: confirm moves only on the alignment "
                            "band's resolutions finer than this (0, or while the band ends coarser than this: the whole "
                            "band). The search itself uses the whole band.", section="Search"),
        "sigma_angle_deg": F("Turn prior width (°)", "Keeps each particle's orientation near its pose at the start of "
                             "this refinement: a Gaussian on the angle it turns. Not in helical refinements or with a "
                             "global search. 0: no prior.", section="Search"),
        "sigma_origin_a": F("Shift prior width (Å)", "Keeps each particle's position near its start: a Gaussian on "
                            "the distance it moves (Largest shift is the hard limit). 0: no prior.", section="Search"),
        "align_lo_a": F("Alignment band from (Å)", "The local search uses only resolutions finer than this (a "
                        "high-pass): low-resolution density that does not move with the particle cannot pull the "
                        "poses; the fit, particle scales and local motion use the same band. While the alignment band "
                        "ends coarser than this, the poses are kept. 0: from the lowest resolution.", section="Search"),
        "subpixel_rotation": F("Rotations between grid points", "Refine the best rotation between the search grid's "
                               "points by a parabola along each of its axes, as positions are (needs a search width of 1 "
                               "or more).", section="Search"),
        "absorb_within_limit": F("Local motion into origins under the limit", "With a largest shift set, the part "
                                 "of the per-image shifts that is one 3D move still goes into each particle's origin, "
                                 "cut at the limit. Jobs made before this setting kept such shifts per image.",
                                 section="Search"),
        "hold_centre": F("Keep the map in place", "After every search each half set's mean particle position is moved "
                         "back to where it started, so the map does not slide through its box and a fixed mask stays "
                         "on the density. The data cannot fix this mean; without the hold a map slid 0.7 - 0.9 Å per "
                         "refinement. Only along the axes the symmetry leaves free (C1: all, Cn: its axis, Dn and "
                         "higher: none). From a start map of another job the particles register to it first: the "
                         "hold begins once the poses settle. Not in helical refinements.", section="Search"),
        "local_radius_a": F("Local motion radius (Å)", "From the middle iteration on, every tilt image of every particle "
                                                      "gets its own small shift, measured together with the particles "
                                                      "within this distance in the same tilt (RELION's per-particle "
                                                      "frame alignment, simplest form). 0: off.", section="Search"),
        "local_motion": F("Local motion model", "Neighbours: each tilt image's shift from the summed cross-correlations "
                                                "of the particles near it in that tilt. Bayesian: Bayesian polishing's "
                                                "prior - one 3D path per particle over the tilts in dose order, "
                                                "neighbours moving alike, smooth over the dose.", section="Search",
                          choices=(("neighbours", "neighbours' sum per tilt"), ("bayesian", "Bayesian (3D paths)"))),
        "local_sigma_vel": F("Bayesian: velocity prior (Å per e/Å²)", "How fast particles are expected to move per unit "
                                                                    "of dose (RELION's s_vel).", section="Search"),
        "local_sigma_div": F("Bayesian: correlation distance (Å)", "Distance over which neighbours' motion stops being "
                                                                  "alike (RELION's s_div).", section="Search"),
        "local_sigma_acc": F("Bayesian: acceleration prior (Å per e/Å²)", "How much a particle's velocity may change "
                                                                        "from tilt to tilt (RELION's s_acc).",
                             section="Search"),
        "drop_frac": F("Leave out the worst-fitting share", "Fraction (0-1) of each tomogram's particles that fit the "
                                                            "map worst, left out of the map (chosen again every "
                                                            "iteration) and of later jobs. 0: all.", section="Search"),
        "particle_scale": F("Per-particle contrast scale", "Fit one amplitude scale per particle, shared by all its "
                                                           "tilts (ice thickness and depth change a particle's "
                                                           "contrast), at its best pose against its own half's map; "
                                                           "used in the pose search and the reconstruction. Median 1, "
                                                           "uncertain scales pulled toward 1, range 0.2 - 5. Off: every "
                                                           "particle 1.", section="Search"),
        "particle_weight": F("Per-particle weight", "Fit: each particle weighs in the map by how well it fits compared "
                                                    "with the other particles of its tomogram and half set (0.5 one "
                                                    "robust standard deviation below the median fit, 0.95 at it) - "
                                                    "a soft form of leaving the worst-fitting share out. Off: every "
                                                    "particle weighs 1.", section="Search",
                             choices=(("off", "off"), ("fit", "from the fit"))),
        "global_iters": F("Searched iterations", "The first iterations search every orientation (a start without "
                                                 "poses: sphere, blob or learned picks); 0: local search only.",
                          section="Search"),
        "global_step_deg": F("Searched step (°)", "Angular step of that search (RELION's healpix order 2: 7.5).",
                             section="Search"),
        "global_cone_deg": F("Searched axis cone (°)", "Axis directions within this angle of each pick's axis "
                                                       "(180: all directions).", section="Search"),
        "global_offset_a": F("Searched shifts (Å)", "Origins within this distance (0: two steps).", section="Search"),
        "join_halves_a": F("Join the halves coarser than (Å)", "Both half sets' references share their average at "
                                                              "resolutions coarser than this, so the halves start in one "
                                                              "frame (RELION: 40 Å); 0: never.", section="Search"),
        "denovo_starts": F("De novo starts", "From picks without poses: this many short starts on a subset of the "
                                             "particles, each from its own random in-plane angles; each half set "
                                             "goes on from the start its own particles fit best above the join "
                                             "resolution, in the run on all particles. 1: one start.", section="Search"),
        "denovo_particles": F("Particles per start", "Particles of each de novo start (one random subset; at most the "
                                                      "particles divided by the starts).",
                              section="Search"),
        "seed": F("Random seed", "The de novo starts' particle subset and in-plane start angles.", section="Search"),
        # (HIV CA at bin 1, mean map-model FSC 4.5-3.5 A in the 5L93 model mask: without 0.467, with 0.504)
        "ref_denmod": F("Density-modified references (RefineX)", "Each half set aligns against its own half map after "
                                                                 "density modification (Density modification's prior, "
                                                                 "with its local signal scale), every iteration once "
                                                                 "the map is finer than the start below, each half "
                                                                 "from its own data alone (its noise from a split of "
                                                                 "its own particles). The maps and their FSC still "
                                                                 "come from the images alone; judge by a model.",
                        section="References"),
        "half_start": F("Each half from its own half map", "Continue a refinement: each half set starts from its own half "
                                                           "map of the reference job (low-passed to the starting "
                                                           "resolution), which keeps each half set's own map; at least "
                                                           "90 % of the particles must be found there, all in the same "
                                                           "half set.", section="References"),
        "ref_denmod_from_a": F("Start below (Å)", "Density-modified references once the map is finer than this.",
                               section="References"),
        # (HIV CA at bin 1: mean map-model FSC 4.5-3.5 A 0.467 -> 0.482; with density-modified references no further
        # gain, 0.507)
        "local_reg": F("Local regularisation", "Each half's reference weighted region by region and band by band by "
                                               "its local signal-to-noise ratio, measured from that half map alone "
                                               "(below 15 Å).", section="References"),
        # (HIV CA at bin 1: map-model 0.467 -> 0.373 while its half-map FSC read Nyquist)
        "wiener": F("FSC regularisation (T)", "Above 0: the half maps are solved with their FSC as the regulariser, as "
                                              "RELION does (RELION's T; 1 = its default), instead of a fixed small "
                                              "one. The half-map FSC can then read much finer while the map gets "
                                              "worse: judge by a model.", section="References"),
        "duplicate_distance_a": F("Duplicates closer than (Å)", "Of particles closer than this in one tilt series only "
                                  "the best-fitting one is used (before the refinement) and goes on to later jobs "
                                  "(after it; RELION's tutorial: 30 Å after the binning-2 refinement). 0: 0.15 × "
                                  "the particle diameter, or half the particles' spacing on their spheres, surfaces "
                                  "or filaments when that is less.", section="Output"),
        "reference_map": F("Reference map file", "Start from this .mrc map instead of a reference job.",
                           section="Reference"),
        "invert_reference": F("Reference has dark matter", "Turn the reference's contrast: for a reference whose "
                              "protein is dark (an average of a tomogram that was not inverted). Off: the reference "
                              "is used as maps are (protein white), inverted only on subtomograms extracted without "
                              "White particles. The images do not decide the contrast at the start: at the poses of "
                              "picks the reference's fit says little.", section="Reference"),
        "sharpen": F("Sharpen", "Sharpen the final map with the job's own mask.", section="Output"),
        "local_res": F("Local resolution", "Also compute the local resolution of the sharpened map.", section="Output"),
        "mtf": F("Detector MTF", "RELION .star MTF file for the sharpening, auto or ideal; empty: none.",
                 section="Output"),
        "mtf_apix": F("MTF pixel size (Å)", "The pixel size the MTF refers to (0: the map's).", section="Output"),
        "gpus": GPUS(False),
    })

# helical subtomogram averaging (tomo_refine.helical_of / helical_impose; docs/guide-sta.md "Helical subtomogram
# averaging"): the same names as Refine3D's helical settings, behind the form's own switch
_STA = "/docs/guide-sta#"
TOMO_HELIX_COMMON = {
    "helical_rise_a": F("Helical rise (Å)", "The rise per subunit. Above 0 the map is helical: the screw is imposed on "
                        "each half map (after it is solved, before the masks and the FSC), the map's z axis is the "
                        "filament axis, origins stay within half a rise along it, and the FSC is measured in a "
                        "cylinder times a taper beyond the central part. Your value: it is never taken from the data. "
                        "0: no helical symmetry.", section=S_HELIX),
    "helical_twist_deg": F("Helical twist (°)", "The twist per subunit; positive is right-handed (RELION's sign).",
                           section=S_HELIX),
    "helical_sym": F("Symmetry about the axis", "Rotational (Cn) or dihedral (Dn) symmetry about the filament axis "
                     "besides the screw. Keep Symmetry at C1.", section=S_HELIX,
                     choices=[["C1", "C1 (none)"], ["C2", "C2"], ["C3", "C3"], ["C4", "C4"], ["C5", "C5"],
                              ["C6", "C6"], ["D1", "D1"], ["D2", "D2"], ["D3", "D3"]], free=True),
    "helical_z_percentage": F("Central part used (fraction)", "The part of the box along the axis the symmetry is "
                              "taken from and the rise / twist scored over, and the length of the mask the resolution "
                              "is measured in (RELION's helical_z_percentage).", section=S_HELIX),
    "helical_outer_a": F("Filament diameter (Å)", "Outer diameter of the cylinder masks. 0: the filament width of the "
                         "Pick in tomograms job (filament mode), else the particle diameter, else 0.9 × the box.",
                         section=S_HELIX),
    "helical_inner_a": F("Lumen diameter (Å)", "Inner diameter of a hollow tube, left out of the masks. 0: none.",
                         section=S_HELIX),
    "helical_search": F("Refine rise and twist", "Searches the rise and twist on each half map alone (the mean while "
                        "the halves are joined), within the window below about the last values and never outside "
                        "the bounds; the values found are imposed. Off: the values given are kept.", section=S_HELIX),
    "helical_rise_min_a": F("Rise search from (Å)", "Lowest rise the search may reach. 0: 3 % below the rise given.",
                            section=S_HELIX),
    "helical_rise_max_a": F("Rise search to (Å)", "Highest rise the search may reach. 0: 3 % above the rise given.",
                            section=S_HELIX),
    "helical_twist_min_deg": F("Twist search from (°)", "Lowest twist the search may reach (same sign as the twist). "
                               "0 for both: 3° either side of the twist given.", section=S_HELIX),
    "helical_twist_max_deg": F("Twist search to (°)", "Highest twist the search may reach. 0 beside a given bound: 3° "
                               "from the twist, but not past 0° (the twist keeps its hand). A result on a bound is "
                               "warned about.", section=S_HELIX),
    "helical_search_rise_frac": F("Search window, rise (fraction)", "Each search tries rises within this fraction "
                                  "of the last value (0: the rise is held).", section=S_HELIX),
    "helical_search_twist_deg": F("Search window, twist (°)", "Each search tries twists within this of the last "
                                  "value.", section=S_HELIX),
    "helical_axis_fit": F("Fit the helical axis", "Before the screw is imposed, each half map's axis is fitted (tilt "
                          "and offset across it, by the screw's own symmetry correlation) and the map and the poses "
                          "are moved with it. Both halves' fits are reported; a disagreement is warned about.",
                          section=S_HELIX),
    "helical_axis_screw": F("Screw for the axis fit", "\"rise / twist\" whose symmetry places the axis, for example "
                            "the groove alone (\"85 / 0\"), which every lattice on that groove shares. Empty: the "
                            "rise and twist above.", section=S_HELIX),
}
TOMO_HELIX_REFINE = {
    "helical_start": F("Helical start", "Map: the reference (or the half maps at the segments' poses). Lattice: a "
                       "cylinder carrying the given lattice. Cylinder: a featureless cylinder. From a lattice or a "
                       "cylinder (or the segments' own map) the half sets are joined for the first iterations; use "
                       "searched iterations then.", section=S_HELIX,
                       choices=[["map", "The reference map"], ["lattice", "A cylinder with the helical lattice"],
                                ["cylinder", "A featureless cylinder"]]),
    "helical_lock_iters": F("Joined iterations (no map start)", "Without a reference map, both half sets align to "
                            "their joint map for this many first iterations, then independently.", section=S_HELIX),
    "helical_lock_res_a": F("Resolution while joined (Å)", "The joint map is low-passed to this.", section=S_HELIX),
    "helical_polarity": F("Polarity per filament", "In the searched iterations each segment is scored in both "
                          "directions of its axis and each filament takes the direction its segments' summed scores "
                          "favour. Local iterations keep the polarity.", section=S_HELIX),
}
TOMO_HELIX_SCAN = {
    "helical_hypotheses": F("Helical hypotheses to compare", "More symmetries scored at these poses, \"rise / twist "
                            "[/ sym]; ...\" in Å and degrees, e.g. \"7.2 / 30.4; 85 / 0\". Each is imposed on each "
                            "half map and compared with the other half (cross-validated FSC in the helical mask) and "
                            "scored on each half alone: a table and a figure, nothing chosen. The job's map uses the "
                            "rise and twist above.", section=S_HELIX),
    "helical_scan_twist": F("Twists to compare (°)", "first:last:step, e.g. 29.5:31.2:0.1, at the rise above or at "
                            "each rise below.", section=S_HELIX),
    "helical_scan_rise": F("Rises to compare (Å)", "first:last:step, e.g. 7.0:7.4:0.05. Empty: the rise above.",
                           section=S_HELIX),
    "helical_scan_hands": F("Both hands", "Both: every compared twist also with the other sign. Given: as typed.",
                            section=S_HELIX, choices=[["both", "Both hands"], ["given", "As typed"]]),
}
TYPES["TomoRefine3D"]["fields"].update({**TOMO_HELIX_COMMON, **TOMO_HELIX_REFINE})
TYPES["TomoReconstructParticle"]["fields"].update({**TOMO_HELIX_COMMON, **TOMO_HELIX_SCAN})
_TOMO_SEC = {"Particles": "Which particles.", "Search": "How each particle's orientation and position are searched.",
             "Masking": "The solvent mask.", "References": "What each half set aligns against.",
             "Reference": "The map to start from.", "Output": "The map, its sharpening and duplicates.",
             "Reconstruction": "How far the map goes.", "Performance": "GPUs and the scratch disk."}
TOMO_REFINED = I("Refinement", "A Subtomogram refinement (or reconstruction): its particles' poses and half maps.")
TOMO_TILTS = I("Tilt series", "An earlier per-tilt correction to start from (e.g. Polish after CTF refinement). Empty: "
                              "the particles' extraction's tilt series.")

TYPES["TomoCtfRefine"] = dict(
    name="Tilt CTF refinement",
    blurb="Fits a defocus offset and an amplitude scale to every tilt of every series, from all the particles seen "
          "in it compared with the refined map: a corrected tilt series to extract the particles again with.",
    needs="A Subtomogram refinement.",
    typical="After a Subtomogram refinement; then Extract tilt stacks (picks: the refinement, tilt series: this job) "
            "and refine again.",
    inputs={"stacks": TOMO_REFINED, "tilts": TOMO_TILTS},
    fields={
        "defocus_range_a": B("Defocus range (Å)", "Offsets searched on each side of each tilt's defocus."),
        "defocus_step_a": F("Defocus step (Å)", "Grid step of the search (refined between grid points).",
                            section="Search"),
        "fit_scale": B("Fit the scale", "Also fit each tilt's amplitude scale."),
        "scale_norm": F("Scales relative to", "all: one level over all tilt series, so a series with weaker signal "
                                              "weighs less (as RELION); series: each series' median 1.",
                        section="Search", choices=[["all", "all series"], ["series", "each series"]]),
        "max_res_a": F("Highest resolution (Å)", "Finest detail used (0: the refinement's resolution).",
                       section="Search"),
        "min_res_a": F("Lowest resolution (Å)", "Coarsest detail used.", section="Search"),
        "bin": F("Binning", "Binning of the tilt images the particles are cut from for the fit (0: the extraction's).",
                 section="Search"),
        "box": F("Box (binned pixels)", "Box the particles are cut in, larger than the particle by the CTF's spread "
                                        "(0: the extraction's box, before its crop).", section="Search"),
        "min_particles": F("Fewest particles", "Tilts seen by fewer particles keep their values.", section="Search"),
        "local_shifts": F("Use the refinement's local motion", "Cut the particles at the refinement's own per-tilt "
                                                                "shifts too.", section="Search"),
        "astigmatism": B("Fit the astigmatism", "Also each tilt's astigmatism (size and angle), kept where particles "
                                                "held out of the fit agree."),
        "dose_bfactor": B("Fit dose B-factors", "Also a B-factor per tilt on top of the dose weighting (relative "
                                                "within its series), from every tilt with enough particles, used in "
                                                "the extraction's and the 3D jobs' weights."),
        "dose_bfactor_model": F("B-factor model", "dose: B rises in proportion to the dose already received, one "
                                                  "slope per tilt series (robust); ssnr: the tilts of all series "
                                                  "pooled by dose into groups, a free B per group from the group's "
                                                  "signal-to-noise ratio against the half maps, interpolated by "
                                                  "dose; tilt: a "
                                                  "free B per tilt (noisy with few particles per tilt).",
                                choices=[["dose", "In proportion to the dose"], ["ssnr", "Per dose group (SSNR)"],
                                         ["tilt", "One per tilt"]],
                                section="Search"),
        "dose_groups": F("Dose groups", "With the per-dose-group model: how many groups the tilts are pooled into.",
                         section="Search"),
        "fit_reference": F("References", "The maps the tilt images are compared with. auto: made again from the "
                                     "particles cut at the fit's box when the stacks were cropped smaller (a crop "
                                     "inside the CTF's spread distorts the refinement's half maps); recut: always "
                                     "made again; refinement: the refinement's half maps.",
                       choices=[["auto", "Automatic"], ["recut", "Made again at the fit's box"],
                                ["refinement", "The refinement's half maps"]], section="Search"),
        "reference_mask": F("Reference mask", "sphere: the references in a sphere 1.2 times the particle's radius; "
                                              "solvent: in the refinement's solvent mask, which can cut the "
                                              "particle's low-resolution density and pull the fitted defocus "
                                              "with the dose.",
                            choices=[["sphere", "Sphere"], ["solvent", "The refinement's solvent mask"]],
                            section="Search"),
        "signal_power": F("Signal power", "halves: the references' signal power from the product of the two half "
                                          "maps, which holds none of their noise; reference: from one half map, "
                                          "noise included.",
                          choices=[["halves", "From both half maps"], ["reference", "From one half map"]],
                          section="Search"),
        "shift_range_a": F("Tilt shift allowed for (Å)", "Each tilt's own image shift, found within this range, "
                                                         "is taken out of its particles before its defocus is "
                                                         "scanned: an alignment shift that has not been polished "
                                                         "would otherwise be read as a defocus change. The tilt "
                                                         "series' shifts are not changed. 0: not looked for.",
                           section="Search"),
        "defocus_envelope": F("Defocus fit with each tilt's envelope", "Fit each tilt's defocus with its own "
                                                                       "signal fall-off with frequency allowed for "
                                                                       "(a B beyond the dose weighting). Off by "
                                                                       "default: mixed results on simulated data.",
                              section="Search"),
        "holdout": F("Held-out share", "Share of each half set's particles held out to judge the astigmatism.",
                     section="Search"),
        "gpus": GPUS_SHARED(),
    })

TYPES["TomoPolish"] = dict(
    name="Tilt alignment polishing",
    blurb="Corrects the alignment shift of every tilt and, by default, each particle's motion over the tilts, from all "
          "the particles seen in it compared with the refined map: a corrected tilt series to extract the particles "
          "again with.",
    needs="A Subtomogram refinement.",
    typical="After a Subtomogram refinement (and Tilt CTF refinement); then Extract tilt stacks and refine again.",
    inputs={"stacks": TOMO_REFINED, "tilts": TOMO_TILTS},
    fields={
        "max_shift_a": B("Largest shift (Å)", "Biggest correction looked for per tilt."),
        "confirm_shifts": F("Only confirmed tilts", "Apply a tilt's shift or warp only when a random half of its "
                                                    "particles confirms it (fitted on one half, the other fits better "
                                                    "with it than without, both ways); the others keep their input. "
                                                    "Off (recommended): every fitted tilt is corrected, which gave the "
                                                    "better maps; the half-set check is still made and reported.",
                            section="Search"),
        "max_res_a": F("Highest resolution (Å)", "Finest detail used (0: the refinement's resolution).",
                       section="Search"),
        "min_res_a": F("Lowest resolution (Å)", "Coarsest detail used.", section="Search"),
        "bin": F("Binning", "Binning of the tilt images the particles are cut from for the fit (0: the extraction's).",
                 section="Search"),
        "box": F("Box (binned pixels)", "Box the particles are cut in, larger than the particle by the CTF's spread "
                                        "(0: the extraction's box, before its crop).", section="Search"),
        "min_particles": F("Fewest particles", "Tilts seen by fewer particles keep their values.", section="Search"),
        "max_grid": B("Image warp grid", "1: one shift per tilt. 2 or 3: a smooth shift field over each tilt image on "
                                         "up to this many control points per side, a finer grid kept only where "
                                         "particles held out of the fit agree."),
        "warp_sigma_a": F("Warp smoothness (Å)", "How far the field's control points may spread about the tilt's "
                                                 "shift.", section="Search"),
        "warp_grid": F("Finer warp grid", "The largest image warp grid as nodes along x and y, for example 6x4 (M's "
                                          "per-tilt grid on 4k x 6k images), up to 8x8; auto: 6 nodes along the "
                                          "image's longer side. Grids from one shift up to it are fitted and each tilt "
                                          "keeps the one its held-out particles gain most on. Empty: square grids up "
                                          "to the image warp grid above.", section="Search",
                       choices=[["", "Off"], ["auto", "auto"], ["4x3", "4x3"], ["6x4", "6x4"]], free=True),
        "warp_halves": F("Warp per half set", "Fit each half set's warp from its own particles alone, so the two half "
                                              "maps share no alignment parameter (gold standard). The fields are kept "
                                              "per particle image: an extraction applies them only with Use the "
                                              "refinement's local motion on and Picks = the refinement polished here "
                                              "or a later refinement of particles extracted at them (otherwise it "
                                              "warns and cuts at the input alignment); the tilt series "
                                              "and its tomograms keep their input's alignment. Not with tilt "
                                              "rotation or joint defocus.", section="Search"),
        "warp_reference": F("Compare with", "own: each particle with its own half map (gold standard). other: with "
                                            "the other half map, which removes the pull of a particle's own noise "
                                            "towards where it was cut but makes each half's positions depend on the "
                                            "other half's map: the next refinement's half maps are then not "
                                            "independent and its FSC is optimistic. Not with per-particle motion or "
                                            "the volume warp. With other, a one-shift grid is fitted by the warp "
                                            "fit rather than the plain correlation peak.",
                            section="Search", choices=[["own", "Own half map"], ["other", "Other half map"]]),
        "holdout": F("Held-out share", "Share of each half set's particles held out to choose the grid.",
                     section="Search"),
        "tilt_rotation": F("Tilt rotation", "Also a small rotation of each tilt (its tilt angle, x tilt and tilt "
                                            "axis), fitted with the image warp and kept only where held-out particles "
                                            "gain; it moves particles by their depth, which a warp cannot.",
                           section="Search"),
        "rotation_sigma_deg": F("Tilt rotation: spread (°)", "How far each rotation component may move from zero.",
                                section="Search"),
        "local_shifts": F("Use the refinement's local motion", "Cut the particles at the refinement's own per-tilt "
                                                                "shifts too.", section="Search"),
        "motion": B("Per-particle motion", "Also each particle's own path over the tilt series in dose order, with "
                                           "neighbours moving alike; the prior's strengths are chosen by tilts left "
                                           "out of the fit, and nothing moves when they gain nothing. On by default; "
                                           "it adds a few minutes per job. Turn it off for warp_reference other."),
        # (measured: about 140 s more per job on the HIV-1 CA tutorial set, bin 1, 21k particles)
        "motion_sigma_vel": F("Motion: velocity (Å per e/Å²)", "How fast a particle is expected to move per unit "
                                                              "dose (0: chosen by held-out tilts).", section="Motion"),
        "motion_sigma_div_a": F("Motion: neighbour distance (Å)", "Over how many Å neighbouring particles move alike "
                                                                  "(0: chosen by held-out tilts; set with the velocity: used as given).",
                                section="Motion"),
        "motion_sigma_acc": F("Motion: velocity change (Å per e/Å²)", "How much a particle's velocity may change "
                                                                      "from one tilt to the next (0: chosen by "
                                                                      "held-out tilts).", section="Motion"),
        "motion_range_a": F("Motion: largest displacement (Å)", "Farthest a particle is looked for from its start "
                                                                "in one tilt (per-particle motion and volume warp).",
                            section="Motion"),
        "volume_warp": B("Volume warp", "A smooth deformation of each tilt series' sample over the exposure, shared by "
                                        "all its particles and depending on depth: a 3D field on a grid over the "
                                        "particles and the dose, one per series and half set. auto: grids up to "
                                        "5x5x3x6 (x, y, z, dose nodes); each series' half set keeps the one its own "
                                        "held-out particles gain most on, none when no grid gains clearly or it has "
                                        "fewer than 50 particles; a grid such as 4x4x3x5 tries up to it; empty: off.",
                         section="Motion"),
        "volume_warp_sigma_a": F("Volume warp: spread (Å)", "How far the field's control values may move from zero.",
                                 section="Motion"),
        "frame_motion": B("Motion within each tilt", "Aligns each tilt's movie frames again against the refined map "
                                                     "from all the particles in the tilt (shifts, or a smooth field "
                                                     "changing over the frames, kept only where held-out particles "
                                                     "gain), and writes new tilt images. Needs the tilt movies."),
        "frame_grid": F("Within-tilt grid", "Control points per side of the smooth field over the frames (1: frame "
                                            "shifts only).", section="Motion within tilt"),
        "frame_sigma_a": F("Within-tilt spread (Å)", "How far the frames' displacements may spread about zero.",
                           section="Motion within tilt"),
        "frame_range_a": F("Within-tilt largest displacement (Å)", "Farthest a frame is looked for from the tilt "
                                                                   "image's alignment.", section="Motion within tilt"),
        "motion_job": F("Movies of", "The Tilt motion correction & CTF job that made these tilt images (0: found up the "
                                     "inputs, or the job with the same tilt-image files when they were imported "
                                     "from a RELION star).", section="Motion within tilt", job_types=("TomoMotionCtf",)),
        "joint_defocus": F("Fit defocus with the alignment", "Also each tilt's defocus, fitted together with its "
                                                              "shift or warp on the same particles and kept only "
                                                              "where held-out particles gain.", section="Search"),
        "defocus_sigma_a": F("Defocus spread (Å)", "How far the joint fit may move each tilt's defocus.",
                             section="Search"),
        "gpus": GPUS_SHARED(),
    })

TYPES["TomoClass3D"] = dict(
    name="Subtomogram 3D classification",
    blurb="Sorts refined subtomograms into several 3D classes at their refined poses (different states, or junk "
          "apart from good particles); a later refinement takes the classes you choose.",
    needs="A Subtomogram refinement (or Reconstruct subtomograms) with its poses.",
    typical="After a Subtomogram refinement; then Subtomogram refinement of the chosen classes (Classes).",
    inputs={"stacks": TOMO_REFINED},
    fields={
        "n_classes": B("Classes", "How many 3D classes."),
        "n_iter": B("Iterations", "Expectation-maximisation iterations at the fixed poses (fewer when the classes stop "
                                  "changing)."),
        "res_a": B("Compared to (Å)", "Finest detail compared between the classes (0: twice the refinement's "
                                      "resolution)."),
        "sym": B("Symmetry", "Point group imposed on every class (your choice; never applied unless the user states it)."),
        "diameter_a": F("Particle diameter (Å)", "The soft sphere's diameter (0: 0.8 x the box).", section="Masks"),
        "mask": F("Mask", "Where the classes are compared: auto = the refinement's mask, none = the soft sphere, or a "
                          "Create mask job / .mrc (a focus mask on a part).", section="Masks"),
        "seed": F("Random seed", "The random first assignment of the particles to classes.", section="Search"),
        "init": F("Start from", "Start from random classes (default) or choose Variability to group particles by "
                                "their covariance coordinates, which can take about twice as long and leave a "
                                "small class that does not recur in both half sets.",
                  section="Search", choices=[["random", "Random classes"], ["variability", "Variability"]]),
        "check_halves": F("Check against the half sets", "Classify each half set alone too and compare the classes "
                                                         "(twice the time): classes of noise do not come back.",
                          section="Search"),
        "local_step_deg": F("Local search step (°)", "Above 0: from the third iteration on, each particle's pose is "
                                                    "also searched near its current one under every class (turns of "
                                                    "this step and small origin moves), so small pose errors do not "
                                                    "blur the classes; the poses written are those of each particle's "
                                                    "class. 0: the refinement's poses as they are.", section="Search"),
        "local_offset_a": F("Local search: largest shift (Å)", "With a local search: origins at most this far from "
                                                              "the refinement's (0: two origin steps).",
                            section="Search"),
        "gpus": GPUS(False),
    })

TYPES["MembraneSegment"] = dict(
    name="Segment membranes",
    blurb="Finds the membranes in tomograms without a trained network: sheets of the membrane's thickness by the "
          "Hessian at several scales, smoothed along each sheet to bridge gaps, kept above a threshold as connected "
          "surfaces; a label map, a mesh and a table per tomogram.",
    needs="Tomograms from Reconstruct tomograms, or a Denoise or Fill the missing wedge job of them.",
    typical="After Reconstruct tomograms, to look at the membranes or to find where membrane proteins sit.",
    inputs={"tomograms": I("Tomograms", "A Reconstruct tomograms job, a Denoise job of one (its denoised "
                                        "tomograms), or a Fill the missing wedge job.")},
    fields={
        "thickness_a": B("Membrane thickness (Å)", "A lipid bilayer is 40-50 Å thick at the resolution of a binned "
                                                   "tomogram; the filter scales follow it."),
        "threshold": B("Threshold", "Response (in units of the tomogram's noise) a membrane must reach. 0: automatic, "
                                    "from a phase-randomised copy of the tomogram. It can be changed on the job's page "
                                    "afterwards without computing again."),
        "min_area_nm2": B("Smallest membrane (nm²)", "Smaller pieces are left out (one side; a vesicle of 50 nm "
                                                     "diameter has about 7,900 nm²)."),
        "bridge_a": B("Bridge gaps (Å)", "How far each sheet's response is spread along its own plane: gaps up to "
                                         "about this close; 0: off."),
        "series": F("Tilt series", "Names of the tomograms to segment, comma-separated; empty: all.", section="Input"),
        "polarity": F("Membranes are", "Dark: darker than the solvent, as in Celeris, RELION and IMOD tomograms.",
                      section="Input", choices=[["dark", "Dark"], ["bright", "Bright"]]),
        "lowpass_a": F("Low-pass (Å)", "Low-pass the tomogram first (0: none).", section="Input"),
        "scales": F("Scales", "Hessian scales as factors of half the thickness; the best one is kept per voxel.",
                    section="Detection"),
        "edge": F("Edge suppression", "Lower: stricter about responses beside the edge of a large dense object "
                                      "(a carbon edge, the side of a cell); 0: off.", section="Detection"),
        "thin": F("Thin to the middle", "Keep each sheet's response only at its middle (the largest value across "
                                        "it) before the threshold, so that noise between membranes does not join "
                                        "them into a web.", section="Detection"),
        "low_frac": F("Hysteresis", "Regions above this fraction of the threshold (above 0, at most 1) that reach "
                                    "the threshold are kept.",
                      section="Detection"),
        "meshes": F("Meshes", "A surface mesh (.obj, Å) of each membrane, for ChimeraX or Blender.", section="Output"),
        "gpus": GPUS(False),
    })

# ------------------------------------------------------------------------------------------------- compute lanes
# The Compute & storage page (This machine, Clusters) and a job form's "Run on" (lanes.py, cluster.py, docs/clusters.md):
# label and help of every lane field; "job": a job's form may change it for that job.
LANE_KINDS = {"slurm": "Slurm", "lsf": "LSF (IBM Spectrum)", "pbs": "PBS Pro / Torque", "sge": "SGE / Grid Engine",
              "custom": "Other (your own commands)"}
LANE_FIELDS = {
    "run_on": dict(label="Run on", help="This machine, or a cluster: the job is then submitted to the cluster's "
                                        "queue when its inputs are ready, and many cluster jobs can run at once."),
    "name": dict(label="Name", help="A short name for this cluster, shown on the jobs that run there (letters, digits, "
                                    "- _ .; e.g. gpu-cluster)."),
    "kind": dict(label="Scheduler", help="The cluster's batch system. Its usual submit script and commands are built "
                                         "in; you fill in the queue and account."),
    "scope": dict(label="Saved for", help="All your projects (a settings file in your home folder) or only this "
                                          "project (its project.json, e.g. for a project's own account). A project's "
                                          "cluster wins over one of the same name for all projects."),
    "queue": dict(label="Queue / partition", job=True,
                  help="The group of nodes the job waits for: Slurm calls it a partition, LSF, PBS and SGE a queue "
                       "(e.g. gpu). Pick one with GPUs. Empty: the cluster's default."),
    "account": dict(label="Account / project", help="The account the cluster charges (Slurm --account, LSF -P, PBS -A, "
                                                    "SGE -P). Empty: your default."),
    "gpus": dict(label="GPUs per job", job=True,
                 help="GPUs the cluster gives each job, all on one node; the job uses all of them (a job type that "
                      "uses one GPU asks for 1). 0 for jobs that need none (masks, sharpening)."),
    "gpu_survey": dict(label="GPUs on the cluster", help="The nodes of this queue and their GPUs: the scheduler's "
                                                         "list (Survey GPUs, also when the cluster is saved) and "
                                                         "nvidia-smi on the node a Test job ran on."),
    "cpus": dict(label="CPU cores", job=True, help="CPU cores per job (reading and decoding movies uses several)."),
    "mem_gb": dict(label="Memory (GB)", job=True, help="Memory per job. A job over it is stopped by the cluster and "
                                                       "shows as failed: out of memory."),
    "mem_per_cpu_gb": dict(label="Memory per CPU core (GB)", job=True,
                           help="For clusters that give out memory by core: when over 0 it is used instead of Memory "
                                "(Slurm --mem-per-cpu; on LSF and PBS the total for the job's cores). 0: Memory is used."),
    "time": dict(label="Time limit", job=True, help="Longest run, hours:minutes:seconds (24:00:00) or "
                                                    "days-hours:minutes:seconds. A job still running then is stopped "
                                                    "by the cluster and shows as failed at its time limit."),
    "extra": dict(label="Extra flags", job=True, help="More scheduler options, one per line, e.g. --qos=high or "
                                                      "--constraint=a100 (Slurm), -R \"select[ngpus>0]\" (LSF)."),
    "hosts": dict(label="Nodes", job=True,
                  help="The nodes a job may run on: any one of those ticked, so the job waits for one of them (for "
                       "example the nodes whose GPUs have the most memory). Any node: wherever the queue has room."),
    "setup": dict(label="Setup lines", help="Shell lines the job runs on the node before Celeris starts, one per "
                                            "line: load modules (module load cuda/12.8), activate the environment "
                                            "Celeris is installed in (conda activate celeris, or source "
                                            "~/venvs/celeris/bin/activate). Empty when the Python below is a full "
                                            "path."),
    "python": dict(label="Python", help="The Python on the node that has Celeris, after the setup lines: usually "
                                        "python, or a full path such as /opt/envs/celeris/bin/python. It must be the "
                                        "same Celeris version as this dashboard's."),
    "scratch": dict(label="Scratch folder", help="A folder on the node's own disk where jobs keep a copy of the "
                                                 "particle images they read again and again (faster than the network "
                                                 "disk). Most clusters give each job one as $TMPDIR (shell variables "
                                                 "are expanded on the node). Empty: no copies."),
    "scratch_gb": dict(label="Scratch size (GB)", help="At most this much in the node's scratch folder (0: as much as "
                                                       "its disk has free)."),
    "path_map": dict(label="Path mapping", help="Only if the nodes see the project under another path: this machine's "
                                                "folder and the same folder on the nodes, one pair per line as "
                                                "/here/path = /there/path. The project and its movies must be on a "
                                                "disk the nodes can read and write."),
    "template": dict(label="Submit script", help="The script submitted for each job. {command} runs the job; {queue}, "
                                                 "{gpus}, {cpus}, {mem_gb}, {time}, {log}, ... are filled in, and a "
                                                 "scheduler line whose value is empty is left out. Empty: the "
                                                 "scheduler's built-in script."),
    "submit": dict(label="Submit command", help="Run on this machine with {script}: the job's script. Prefix it with "
                                                "ssh login-node when only a login node can submit."),
    "status": dict(label="Status command", help="Lists the jobs ({ids}: their cluster ids, comma-separated; "
                                                "{ids_sp}: space-separated)."),
    "final": dict(label="Finished-jobs command", help="Tells how jobs that left the queue ended ({id} or {ids}): "
                                                      "sacct, bjobs -l, qstat -x, qacct."),
    "cancel": dict(label="Cancel command", help="Cancels one job: {id}."),
    "job_id": dict(label="Job id pattern", help="A regular expression with one (group): the cluster's job id in "
                                                "the submit command's answer."),
    "parse": dict(label="Status format", help="How the status command's lines are read: slurm, lsf, pbs, sge, or "
                                              "simple (one job per line: id, then pending / running / done / "
                                              "failed)."),
    "poll_s": dict(label="Check every (s)", help="How often the cluster is asked about this lane's jobs. The cluster's "
                                                 "controller is shared: not more often than needed."),
    "stuck_s": dict(label="Stuck after (s)", help="A job the cluster reports as running, whose node has not started "
                                                 "Celeris and whose log has not grown for this long, is taken as stuck "
                                                 "on a broken node: the node is left out and the job submitted again. "
                                                 "Raise it when the setup lines are slow and silent (a large "
                                                 "environment on a network file system). Default 300."),
    "chain": dict(label="Jobs per submission", help="Jobs queued on each other on this cluster with the same "
                                                    "resources go in one cluster job, one after another, up to this "
                                                    "many: the queue wait and the start of Python on the node are "
                                                    "paid once. 1: every job by itself."),
    "pack": dict(label="Pack ready jobs", help="Also jobs that do not wait for each other (several template "
                                               "searches on the same tomograms, say) go in one cluster job when they "
                                               "are ready together, up to the jobs per submission, one after another. "
                                               "A failed one stops only the jobs queued on it. Off: each runs as a "
                                               "cluster job of its own, side by side."),
    "movie_parts": dict(label="Movie parts", job=True,
                        help="Motion correction, picking and extraction run as up to this many cluster jobs at once, "
                             "each on its share of the movies (at least 10 each) and with its own GPU. 1: one job."),
    "max_submits_day": dict(label="Submissions per day", help="The most scripts this project submits to this cluster "
                                                             "in any 24 hours (each part and each resubmission counts). "
                                                             "At the limit a ready job waits in the queue, its card "
                                                             "saying until when. A safety limit: a scheduler shared by "
                                                             "many can lose jobs under a flood of submissions."),
    "live_long": dict(label="Live: one long job", help="A Live session's stages on this cluster (motion, picking and "
                                                       "extraction, continuous 2D, continuous refinement) each run as "
                                                       "one cluster job for the whole session, which the dashboard "
                                                       "feeds new movies and particles while it runs; near the lane's "
                                                       "time limit it ends between rounds and one new submission goes "
                                                       "on. No: for a cluster that cannot hold a job that long - the "
                                                       "movie stages are submitted again in batches (below)."),
    "live_every_s": dict(label="Live: submit every (s)", help="Only with one long job off: a Live session's motion, "
                                                              "picking and extraction on this cluster are submitted "
                                                              "again for new movies at most this often (sooner once the "
                                                              "batch below waits; the rest when the collection is "
                                                              "over)."),
    "live_batch": dict(label="Live: batch (movies)", help="Only with one long job off: a Live session's movie stage on "
                                                          "this cluster is submitted again at once when this many new "
                                                          "movies wait. 0: only by time."),
    "avoid_hosts": dict(label="Nodes left out", help="Nodes this cluster's jobs are not sent to: a job that sat "
                                                     "\"running\" on a node for 5 minutes without starting puts the "
                                                     "node here and goes to another one; Use again takes it back."),
    "shell": dict(label="Shell", help="A command that opens a shell where the cluster's commands run, kept open "
                                      "between them, e.g. ssh -T login-node bash --norc --noprofile -s: one login for "
                                      "all commands (a login that sets up conda can take seconds each). Empty: each "
                                      "command by itself."),
    # This machine (the Compute & storage page's first part)
    "jobs_per_gpu": dict(label="Jobs per GPU", help="1: one job per GPU (the safe choice). 2 or more: a further job "
                                                    "may start on a GPU that already runs one when it has at least 4 GB "
                                                    "free, and each job gets a share of the card's memory (over it the "
                                                    "job stops with an out-of-memory error, its neighbours go on). Saved "
                                                    "for this machine: every project and user. Jobs already running keep "
                                                    "what they started with."),
    "job_jobs_per_gpu": dict(label="Jobs per GPU", help="This job's own limit: the most jobs it accepts on its GPU, and "
                                                        "so its share of the memory. Machine's setting: as the rest. 1: "
                                                        "it waits for an empty GPU, and nothing joins it."),
    "gpu_busy_ok": dict(label="GPU in use by another program", help="A GPU another program uses (not a Celeris job, e.g. "
                                                                    "someone else's calculation) is left alone unless "
                                                                    "this is on: then this job may start beside it, in "
                                                                    "what memory it has left."),
    # a job form whose input still runs (scheduler.FOLLOWS: a Pick / DeepPick / Curate on a running Motion correction, an Extract
    # on a running picking job)
    "follow": dict(label="Start", help="Beside it, the job takes a GPU of its own (or shares one when jobs per GPU "
                                       "allows), and stops with its input if that is stopped or fails, its work kept "
                                       "(Resume goes on). A Curate starts once 20 micrographs are there."),
    "resume": dict(label="Resume", help="The same job again: every micrograph and particle stack it made is kept, the "
                                        "last ones it wrote are checked and made again if cut short, and the jobs that "
                                        "ended with it (its movie chain, a job beside it, jobs queued on it) are queued "
                                        "again too."),
    "exclude_gpus": dict(label="Left out", help="The queue of every project and user on this machine starts no job on a "
                                                "ticked GPU, as long as it stays ticked."),
    "local_scratch": dict(label="Scratch folder", help="A folder on a fast disk of this machine (a local SSD, not a "
                                                       "network drive). Jobs copy the particle images there the first "
                                                       "time they read them, and every later job reads the copy. "
                                                       "Empty: no copies, jobs read the images where they are."),
    "local_scratch_gb": dict(label="Size limit (GB)", help="At most this much is kept there; the copies used longest "
                                                           "ago are removed first. 0: as much as the disk has free "
                                                           "(less 5 %)."),
    "scratch_scope": dict(label="Applies to", help="All my projects on this machine (saved in your settings file), or "
                                                   "only this project (saved in its project.json; it then wins over "
                                                   "the setting for all projects)."),
}


# ------------------------------------------------------------------------------------------------------- merging
def _order() -> dict:
    out, n = {}, 0
    for gi, (g, types) in enumerate(GROUPS):
        for t in types:
            out[t] = (g, gi, n)
            n += 1
    return out


def display_name(job_type: str) -> str:
    """The plain name of a job type (the type itself when unknown)."""
    m = TYPES.get(job_type)
    return m["name"] if m else EXTRA_NAMES.get(job_type, job_type)


def missing_input(job_type: str, name: str, doc: str = "") -> str:
    """The error for a required input left empty, in the form's words: the type's plain name, the input's label and
    help (not the list of every job type the input takes)."""
    m = TYPES.get(job_type, {}).get("inputs", {}).get(name) or {}
    label, help_ = m.get("label") or _label(name), (m.get("help") or doc or "").strip()
    if help_ and help_[-1] not in ".:)":
        help_ += "."
    return f"{display_name(job_type)}: {label} input ('{name}') is required." + (f" {help_[:1].upper()}{help_[1:]}" if help_ else "")


def _label(name: str) -> str:
    unit = " (Å)" if name.endswith("_a") else ""
    s = (name[:-2] if unit else name).replace("_", " ").strip()
    return s[:1].upper() + s[1:] + unit


# the jobs that read particle images: their stacks may be copied to a local scratch disk first (scratch.py)
SCRATCH = F("Scratch disk", "Copy the particle images to the fast local scratch disk and read them from there (the "
                            "folder is set on the Project > Compute & storage page, or by the cluster). auto: when "
                            "they are on another disk than the scratch directory (a network or a slow drive); on: "
                            "always; off: read them where they are.", section="Performance",
            choices=[["auto", "auto"], ["on", "on"], ["off", "off"]])
for _t in ("Class2D", "InitialModel", "Refine3D", "HeteroRefine", "Class3D", "LocalRefine", "CtfRefine", "MapScore",
           "Modes3D", "MultiBody", "Subtract", "SubParticles", "Reconstruct", "ParticleCurve", "BestMicrographs", "Sieve", "TomoRefine3D", "TomoReconstructParticle", "TomoCtfRefine",
           "TomoPolish", "RefineChain", "AttributeGains", "TomoClass3D"):
    TYPES[_t]["fields"]["scratch"] = SCRATCH


TYPES["Refine3D"]["fields"]["scratch"] = dict(SCRATCH, section=S_COMPUTE)


# ---------------------------------------------------------------------------------------- foldable sections of a form
# A type with "sections" draws its advanced settings as folded sections in this order, each with one line of help and a
# count of its changed values (web/formsections.js); `apart` = outside More settings behind its own switch, folded away
# unless the job uses it. Only names: nothing here changes a job. tests/test_uimeta.py checks every advanced setting is
# in a listed section.
def _sec(name, help, guide="", switch=""):
    d = dict(name=name, help=help)
    if guide:
        d["guide"] = guide
    if switch:
        d.update(apart=True, switch=switch)
    return d


_SPA = "/docs/guide-spa#"
REFINE3D_SECTIONS = [
    _sec(S_START, "Other ways to start: a map file, a changed symmetry, particles added since the poses' job.",
         _SPA + "symmetry-and-starting-map"),
    _sec(S_SPEED, "How much of each image is loaded and how long the job runs: the main time and memory controls.",
         _SPA + "resolution-and-speed"),
    _sec(S_POSE, "How each particle's orientation and shift are searched, and the second chance for badly fitting ones.",
         _SPA + "pose-search"),
    _sec(S_MASK, "The solvent mask is under Settings; this is the circle on the images during alignment.",
         _SPA + "masks"),
    _sec(S_LR, "Details of the local regularisation you turn on under Settings; the defaults are the measured ones.",
         _SPA + "local-regularisation"),
    _sec(S_REF, "Sharper references for the alignment only: the map and its FSC still come from the images alone.",
         _SPA + "reference-improvements"),
    _sec(S_RECON, "How each particle counts in the map.", _SPA + "reconstruction"),
    _sec(S_POSEW, "The values behind \"How particles go into the map\": soft insertion, marginalisation, finer "
                  "and wider local grids. Leave them as they are unless you are testing them.", _SPA + "reconstruction"),
    _sec(S_SHARP, "The sharpened map, B-factor and local resolution made at the end of the job.", _SPA + "sharpening"),
    _sec(S_COMPUTE, "Which GPUs, the scratch disk, and how much to keep for later checks.", _SPA + "compute-and-records"),
    _sec(S_HELIX, "Screw symmetry for filament segments: rise, twist, how the map starts, how far segments may move.",
         "/docs/guide-helical#helical-refinement-with-pose-refinement", switch="Helical refinement (filaments)"),
]
TYPES["Refine3D"]["sections"] = REFINE3D_SECTIONS
# the expert override of the duplicate rule (jobs.remove_duplicates, tomo_refine.TomoSet.load), one entry per type
_KEEP_DUP = ("Keep duplicates (expert)", "Keep particles picked twice (centres closer than half the picking "
             "diameter on one micrograph; for subtomograms 0.15 × the diameter, or half the spacing on a sphere, surface or filament, in one tilt series). Off: of each such "
             "pair only the better-fitting particle is used, before the half sets are made. On: they are counted and "
             "kept, and if they fall in different half sets the FSC is inflated - the half-set record marks the "
             "result compromised above 2 %.")
for _t, _s in (("Class2D", "Classification"), ("InitialModel", "Other"), ("Refine3D", S_RECON),
               ("HeteroRefine", S_RECON), ("Class3D", "Classification"), ("LocalRefine", S_RECON),
               ("Reconstruct", "Reconstruction"), ("TomoRefine3D", "Output"), ("TomoReconstructParticle", "Particles")):
    TYPES[_t]["fields"]["keep_duplicates"] = F(*_KEEP_DUP, section=_s)
# the subtomogram jobs' sections (their helical settings apart behind a switch, as Refine3D's)
for _t in ("TomoRefine3D", "TomoReconstructParticle"):
    _used = []
    for _e in TYPES[_t]["fields"].values():
        if _e["level"] == "advanced" and _e["section"] not in _used:
            _used.append(_e["section"])
    TYPES[_t]["sections"] = [_sec(n, _TOMO_SEC.get(n, n + ".")) for n in _used if n != S_HELIX] + [
        _sec(S_HELIX, "Screw symmetry for filament segments: rise, twist, the masks, and (reconstruction) other "
                      "rise / twist hypotheses compared at these poses.", _STA + "helical-subtomogram-averaging",
             switch="Helical (filaments)")]

# the other 3D jobs share many of these settings: the same section names, by a table of names
SHARED_3D = {"sharpen": S_SHARP, "local_res": S_SHARP, "mtf": S_SHARP, "mtf_apix": S_SHARP, "gpus": S_COMPUTE,
             "scratch": S_COMPUTE, "save_iterations": S_COMPUTE, "seed": S_COMPUTE, "max_res_a": S_SPEED, "n_iter": S_SPEED,
             "res_start_a": S_SPEED, "n_local": S_POSE, "min_step_deg": S_POSE, "subpixel": S_POSE, "diameter_a": S_MASK,
             "drop_frac": S_RECON, "marginalize": S_RECON, "particle_scale": S_RECON, "local_reg": S_LR,
             "particle_weights": S_RECON, "particle_weights_from_a": S_RECON,
             "ewald": S_RECON, "limit_tilt_deg": S_POSE, "limit_tilt_min_deg": S_POSE, "limit_tilt_max_deg": S_POSE,
             "helix": S_HELIX}
S_CLASS, S_FOCUS, S_LIMITS = "Classification", "Focused classification", "Search limits and priors"
_SEC_HELP = {s["name"]: s["help"] for s in REFINE3D_SECTIONS}
_SEC_HELP.update({S_SPEED: "How much of each image is loaded and how long the job runs.",
                  S_POSE: "How each particle's orientation and shift are searched.",
                  S_MASK: "The circle on the images during alignment, and the mask during refinement.",
                  S_LR: "The region-by-region regularisation of the references (as in 3D refinement).",
                  S_CLASS: "How the classes start and how particles are shared among them.",
                  S_FOCUS: "Comparing only one region, or each subunit of a symmetric particle.",
                  S_LIMITS: "How far poses may move from the input, and how gently they are held to it."})
# the refinement core (refinecore.py): a core setting a job type has no entry of its own for takes Refine3D's - its
# label, help, level and section, written once
from .refinecore import CORE_FIELDS as _CORE
TYPES["MultiBody"]["fields"]["overlap"] = F(
    "Where body masks overlap",
    "Exclusive: for each body only the parts of the other bodies outside its own mask are subtracted, so the density "
    "in an overlap belongs wholly to the body being refined and every body's map is complete inside its mask. Shared: "
    "the other bodies' whole masked maps are subtracted and an overlap's density is split between the bodies (the "
    "bodies' half maps then disagree at low resolution when the masks overlap much).",
    section="Reconstruction", choices=[["exclusive", "Exclusive (default)"], ["shared", "Shared"]])
TYPES["MultiBody"]["fields"]["accept"] = F(
    "Keep a body's own poses",
    "Only if held-out data agree: a body keeps its own poses only when poses found from one half of the image "
    "frequencies explain the other half better than the consensus pose does (needs the motion check). A body that "
    "fails is put back at the consensus poses, so it ends as the consensus left it, not worse. Always: every body "
    "keeps its poses.",
    section="Pose search", choices=[["held_out", "Only if held-out data agree (default)"], ["always", "Always"]])
TYPES["MultiBody"]["fields"]["prior"] = F(
    "Body priors",
    "Learned: each body's prior on its turn and shift from the consensus starts narrow and is re-estimated every "
    "iteration from the particles, never wider than the two sigma settings - a body the images do not pin down stays "
    "at the consensus, one that moves widens its own prior. Fixed: the two sigma settings as given for every body.",
    section="Pose search", choices=[["learned", "Learned from the data (default)"], ["fixed", "Fixed"]])
TYPES["MultiBody"]["fields"]["pose"] = F(
    "Body pose from the search",
    # (Best candidate was the first version; on real data it let the bodies drift by a grid step every iteration)
    "Posterior mean: each body's new pose is the average of the searched poses weighted by their probability, so a "
    "body the images do not pin down stays where it is. Best candidate: the single best grid pose; bodies can drift by "
    "a grid step every iteration.",
    section="Pose search", choices=[["mean", "Posterior mean (default)"], ["max", "Best candidate"]])
TYPES["MultiBody"]["inputs"]["latent"] = I(
    "Latent job (class-seeded start)",
    "Optional: a Modes of variation or Mode maps job of the same particles. With Class-seeded start set to "
    "From the latent job, its coordinates group the particles by conformation.")
TYPES["MultiBody"]["fields"]["seed"] = F(
    "Class-seeded start (experimental)",
    "From the latent job: the particles are grouped by their coordinates in the latent job given as input, each "
    "group's maps are reconstructed at the consensus poses at low resolution, and every body is fitted rigidly into "
    "each group's map; each particle's bodies then start at their group's fit instead of at the consensus pose. For "
    "a body that moves so far that the consensus map hardly holds it. The grouping uses both half sets, which the "
    "half-set record states. Off: every body starts at the consensus pose.",
    section="Pose search", choices=[["off", "Off (default)"], ["latent", "From the latent job"]])
TYPES["MultiBody"]["fields"]["seed_groups"] = F(
    "Groups of the class-seeded start", "How many conformational groups the particles are cut into (fewer when a "
    "group would hold under about 600 particles).", section="Pose search")
TYPES["MultiBody"]["fields"]["seed_res_a"] = F(
    "Resolution of the class-seeded start (Å)", "The group maps are reconstructed, and the bodies fitted into them, "
    "at this resolution.", section="Pose search")
TYPES["MultiBody"]["fields"]["pivot"] = F(
    "Bodies turn about (experimental)",
    "Their centre: the search turns each body about its mask's centre. Their interface: about the middle of the "
    "body mask's overlap with the other masks, where a hinged body is attached, so a turn needs no large shift of "
    "the body's centre.",
    section="Pose search", choices=[["centre", "Their centre (default)"], ["interface", "Their interface"]])
TYPES["MultiBody"]["fields"]["boot_iters"] = F(
    "Wide start stage: iterations (experimental)",
    "This many first iterations search widely at low resolution (the three settings below), with the body priors "
    "starting at the two sigma settings, before the usual iterations. 0: off.", section="Pose search")
TYPES["MultiBody"]["fields"]["boot_res_a"] = F(
    "Wide start stage: resolution (Å)", "The alignment resolution of the wide start stage.", section="Pose search")
TYPES["MultiBody"]["fields"]["boot_step_deg"] = F(
    "Wide start stage: angular step (°)", "The step of the wide start stage's search; it is not halved.",
    section="Pose search")
TYPES["MultiBody"]["fields"]["boot_local"] = F(
    "Wide start stage: search width", "Steps searched on each side of the current orientation, per rotation axis, "
    "in the wide start stage.", section="Pose search")
TYPES["MultiBody"]["fields"]["boot_pose"] = F(
    "Wide start stage: pose taken", "Posterior mean or the best candidate, in the wide start stage.",
    section="Pose search", choices=[["mean", "Posterior mean (default)"], ["max", "Best candidate"]])
TYPES["HeteroRefine"]["fields"]["class_refine_iters"] = F(
    "Refine each class alone afterwards (iterations)",
    "After the classification, each class that is not a decoy is refined alone for this many iterations, from its own "
    "poses and half maps and at its own resolution - during the classification every class is aligned at the worst "
    "class's resolution. The single-model settings of this form (density-modified references, local regularisation, "
    "several poses per particle, noise per micrograph) act in this stage. 0: off.", section="Classification")
# HeteroRefine's own words where its default differs from Refine3D's (particle_scale off, insertion best)
TYPES["HeteroRefine"]["fields"]["particle_scale"] = F(
    "Per-particle contrast scale", "A contrast scale for every particle, used in the search and the reconstruction. Off "
    "by default here: with decoy classes the scale lets a decoy take the real class's particles. When on, it is off in "
    "the classification if a decoy class is given and on in the per-class refinement.", section=S_RECON)
TYPES["HeteroRefine"]["fields"]["insertion"] = B(
    "How particles go into the map",
    "Best pose: each particle at its single best orientation (the default). Soft final iteration: after the "
    "refinement, one more iteration puts each particle in at all its likely orientations, weighted by their "
    "probability. 4 best poses: weighted, in every iteration. Soft in every iteration: experimental. A value changed "
    "under the detailed settings wins over this choice.",
    choices=[["best", "Best pose (default)"], ["final", "Best pose, then one soft final iteration"],
             ["top4", "4 best poses, weighted"], ["every", "Soft in every iteration (experimental)"]])
# MultiBody's own words for the core settings it runs differently (they showed Refine3D's help and records: its
# marginalize default is 8, local_reg was basic with Refine3D's gains)
_R3 = TYPES["Refine3D"]["fields"]
TYPES["MultiBody"]["fields"].update(
    local_reg=dict(_R3["local_reg"], level="advanced", section=_R3["local_reg"].get("section") or S_LR,
                   help="Weights each body's references band by band by their own local SNR. Not validated on real "
                        "multi-body data."),     # (simulated hinge: neutral, r 0.980 either way; median error 1.43 vs
                                                 # 1.46 deg)
    marginalize=dict(_R3["marginalize"], help="Each body's half maps from every particle at its this many most "
                                              "probable rotations of the search, weighted (Nakane et al. 2018). 0: at "
                                              "the one pose - a mobile body then blurs further each iteration. "
                                              "Default 8."),
    particle_scale=dict(_R3["particle_scale"], help="One contrast scale per particle for all its bodies, fitted "
                                                    "every iteration against the sum of the bodies' models."),
    ref_denmod=dict(_R3["ref_denmod"], help="Each body's scoring references density-modified (its mask the "
                                            "envelope; each half from its own data), below ref_denmod_from_a."),
)
for _t in ("LocalRefine", "HeteroRefine", "MultiBody"):
    for _k in _CORE:
        TYPES[_t]["fields"].setdefault(_k, TYPES["Refine3D"]["fields"][_k])
for _t, _extra in (("HeteroRefine", {"keep_duplicates": S_RECON, "mask_tighten": S_MASK, "soft": S_CLASS, "decoy_res_a": S_CLASS, "global_search": S_POSE,
                                     "global_res_a": S_POSE, "search_new": S_POSE, "check_halves": S_CLASS}),
                   ("Class3D", {"keep_duplicates": S_CLASS, "init": S_CLASS, "reg_t": S_CLASS, "soft": S_CLASS, "class_priors": S_CLASS, "n_iter": S_CLASS,
                                "check_halves": S_CLASS, "sym_expand": S_FOCUS, "relax_sym": S_FOCUS,
                                "subtract": S_FOCUS}),
                   ("LocalRefine", {"keep_duplicates": S_RECON, "prior_angle_deg": S_LIMITS, "prior_shift_a": S_LIMITS, "recentre_angles": S_LIMITS,
                                    "recentre_shifts": S_LIMITS, "prior_centre": S_LIMITS, "mask": S_MASK, "mask_tighten": S_MASK,
                                    "step_deg": S_POSE, "height_defocus": S_POSE, "height_sign": S_POSE,
                                    "ref_denmod": S_RECON, "ref_denmod_from_a": S_RECON,
                                    "ref_denmod_strength": S_RECON, "soft_final": S_RECON})):
    _names = {**SHARED_3D, **_extra, **{k: S_HELIX for k in TYPES[_t]["fields"] if k.startswith("helical_")}}
    _used = []
    for _k, _e in TYPES[_t]["fields"].items():
        if _e["level"] == "advanced":
            _e = TYPES[_t]["fields"][_k] = dict(_e, section=_names.get(_k) or _e["section"])    # dict: SHARPEN, SCRATCH ... are shared entries
            _used.append(_e["section"])
    _all = [S_START, S_CLASS, S_FOCUS, S_LIMITS, S_SPEED, S_POSE, S_POSEW, S_MASK, S_REF, S_LR, S_RECON, S_SHARP,
            S_COMPUTE]
    TYPES[_t]["sections"] = [_sec(n, _SEC_HELP[n]) for n in _all if n in _used]
    if S_HELIX in _used:
        TYPES[_t]["sections"].append(_sec(S_HELIX, "Helical classes of filament segments: each class's screw "
                                                   "symmetry, and whether a filament is one class.",
                                          "/docs/guide-helical#helical-3d-classification",
                                          switch="Helical classes (filaments)"))


# the built-in settings presets (jobpresets.BUILTIN: name + a plain one-line "when to use it"; the form's Preset picker
# also lists the user's and the project's): annotate() adds each type's to its entry
from .jobpresets import BUILTIN as PRESETS, DEFAULT_LINE, DEFAULT_WHEN, when_of  # noqa: E402

# other spellings each run-time reader takes for a fixed-choice text setting (jobspec.coerce accepts them, the form
# does not offer them), by (job type or "*", setting) - read off the parser named in each comment, so no value an API
# caller used before the choice check regresses
ACCEPTS = {
    ("*", "large_set"): ("", "true", "false", "1", "0", "yes", "no"),              # jobs.large_on
    ("FitModel", "morph_half"): ("", "0", "none", "off"),                          # modelfit.morph_work_half
    ("ModelMorph", "fit_half"): ("", "0", "none", "off"),                          # modelmorph.fit_work_half
    ("InitialModel", "sgd_center"): ("true", "false", "1", "0", "off"),            # sgd3d.centring
    ("InitialModel", "mask"): ("dynamic", "sphere"),                               # jobs.run_initial_model
    ("*", "truncate"): ("",),                                                      # str(s.truncate or "off")
    ("TomoPick", "filament_sheet_test"): ("",),                                    # str(... or "auto")
    ("Extract", "dark"): ("true", "false", "yes", "no", "on", "off", "1", "0", "dark", "invert", "white", "keep",
                          "auto", "", "none"),                                      # pipeline.resolve_dark
}
# words a reader takes for a fixed-choice setting that coerce stores as the choice they mean (the form, a copy and a
# paste then show that choice): {(type, setting): {word: choice}}
MEANS = {
    ("TomoMotionCtf", "flip_y"): {"": "no", " ": "no", "true": "yes", "1": "yes", "on": "yes", "y": "yes",
                                  "false": "no", "0": "no", "off": "no", "n": "no"},     # tomo_preprocess.frames_flipped
    ("Refine3D", "global_method"): {"bounded": "beam"},       # the beam search's earlier name (Refine3DSettings.renamed)
}
for (_t, _k), _a in MEANS.items():
    if _k in (TYPES.get(_t, {}).get("fields") or {}):
        TYPES[_t]["fields"][_k] = dict(TYPES[_t]["fields"][_k], means=dict(_a))
for (_t, _k), _a in ACCEPTS.items():
    for _tt, _m in TYPES.items():
        if (_t == "*" or _t == _tt) and _k in (_m.get("fields") or {}):
            _e = _m["fields"][_k]
            _m["fields"][_k] = dict(_e, accepts=list(dict.fromkeys(list(_e.get("accepts") or ()) + list(_a))))

# number settings with a range (lo, hi[, lo_open, hi_open]; None: no bound), by (job type or "*", setting): added to
# the fields' entries (F bounds); jobspec.coerce refuses values outside (bounds_of). These
# passed coerce and failed inside the run (a quantile 1.5, a padding of 7, a grid step 0: a division by zero) or ran
# wrongly (normal_sign 5 widened the cone)
BOUNDS = {
    ("*", "pad"): (0, 2),                                  # 0 automatic, 1 or 2 (every type's help)
    ("*", "drop_frac"): (0.0, 1.0, False, True),           # a share of the particles
    ("MapScore", "quantile"): (0.0, 1.0),               # (np.quantile: 0 and 1 are the ends)
    ("MapScore", "keep_fpr"): (0.0, 1.0),               # (calibrate: 0 keeps none of the controls above)
    ("MapScore", "res_a"): (0.0, None, True, False),      # (Scorer: a band to res_a; 0 has none)
    ("MapScore", "psi_step"): (0.0, None, True, False),   # (in-plane angles 0, step, ...: 0 never ends)
    ("MapScore", "n_dirs"): (1, None),
    ("TomoPick", "normal_sign"): (-1, 1),
    ("TomoCtfRefine", "defocus_step_a"): (0.0, None, True, False),
    ("TomoCtfRefine", "holdout"): (0.0, 1.0, True, True),
    ("TomoPolish", "holdout"): (0.0, 1.0, True, True),
    ("TomoRefine3D", "n_local"): (0, None),           # (0: the identity rotation grid, valid)
    ("TomoRefine3D", "global_step_deg"): (0.0, None, True, False),
    ("CtfRefine", "step_a"): (0.0, None, True, False),
    ("Sharpen", "edge_shells"): (1, None),
}
# settings that act only when another setting has one of some values, by (job type, setting): (that setting, values).
# Added to the entries (`when`): the form shows the row only then and sends the default otherwise (the value did
# nothing), and jobspec.when_refusal refuses a non-default value outside them when the job is made. Each checked
# against the run path
_LEARNED, _NET = ("learned",), ("learned", "filament_net")
_ANY_NET = ("learned", "filament_net", "pretrained")
WHEN = {
    **{("TomoPick", k): ("mode", _LEARNED) for k in ("loss", "expected", "membranes")},
    ("TomoPick", "expected_factor"): ("mode", ("learned", "pretrained")),     # (pretrained: its fine-tuning prior)
    **{("TomoPick", k): ("mode", ("pretrained",)) for k in ("pretrained_class", "pretrained_threshold",
                                                            "finetune_steps")},
    **{("TomoPick", k): ("mode", _NET) for k in ("negatives", "threshold_rule", "steps")},
    **{("TomoPick", k): ("mode", _ANY_NET) for k in ("positives", "network", "train_series", "fdr_q")},
    # (_run_learned and tomo_filnet read these)
    **{("TomoPick", k): ("mode", ("filament_net",)) for k in ("filament_left_out", "filament_label_score",
                                                              "filament_label_min_segments", "filament_prior",
                                                              "filament_arrays")},   # tomo_filnet
    **{("TomoPick", k): ("mode", ("spheres",)) for k in ("radius_min_a", "radius_max_a", "shell_width_a",
                                                               "sphere_refine", "sphere_completeness")},
    **{("TomoPick", k): ("mode", ("membrane",)) for k in ("surfaces", "membrane_labels", "membrane_side",
                                                          "membrane_offset_a")},   # _membrane_surfaces
    **{("TomoPick", k): ("mode", ("star",)) for k in ("apply_offsets", "trajectories")},
    **{("DeepPick", k): ("network", (0, "", "none")) for k in ("expected_per_micrograph", "train_micrographs",
                                                              "steps", "start", "loss", "retrain_route",
                                                              "carry_negatives")},   # a reused network: nothing trained
    **{("TomoImport", k): ("star", ("",)) for k in ("kv", "cs_mm", "amp_contrast", "hand", "dose_per_tilt")},
    # (a RELION star gives them: tomo_io.read_tilt_series applies only apix and tilt_axis_deg over it)
    **{("Denoise", k): ("network", (0, "", "none")) for k in ("train_items", "held_out", "time_s", "steps", "patch_px",
                                                             "batch", "width", "levels", "start", "step_timing")},
    **{("FilamentNet", k): ("network", (0, "", "none")) for k in ("trace_positives", "trace_score",
                                                                 "trace_micrographs", "train_micrographs", "steps")},
    # (denoise.run_denoise / filamentnet.training_set: a reused network trains nothing)
    ("TomoAlign", "auto_progressive"): ("bead_gate", (True,)),   # tomo_engines: candidate = gated and auto_progressive
    ("LocalRefine", "mask_tighten"): ("mask", ("dynamic",)),   # a static mask is a tensor: never tightened
    # Subtract: revert writes no image and subtracts nothing (subtract.run_revert reads copies only); the rest is read
    # by run_subtract only
    **{("Subtract", k): ("revert", (False,)) for k in ("mask_marks", "sym_expand", "subtract", "recentre", "box", "res_a",
                                                       "scale", "res_lo_a", "pad", "dtype", "particle_format", "batch",
                                                       "gpus", "scratch")},
    ("Subtract", "copies"): ("revert", (True,)),
    ("Refine3D", "mask_tighten"): ("mask", ("auto", "dynamic")),   # (abinitio: a str solvent mask; solvent_mask_arg
                                                                   # maps dynamic to auto)
    ("Refine3D", "membrane_mask_band"): ("membrane", ("auto", "on")),   # (jobs_refine3d.membrane_args: never read
                                                                        # with membrane off)
}
for (_t, _k), (_c, _v) in WHEN.items():
    if _k in (TYPES.get(_t, {}).get("fields") or {}):
        TYPES[_t]["fields"][_k] = dict(TYPES[_t]["fields"][_k], when=dict(setting=_c, values=list(_v)))
# settings whose default depends on another setting's value, by (job type, setting): (that setting, {value: default}).
# A setting not given takes it when the job is made (jobs._checked_job, under the given settings); the form switches a
# value still at the old choice's default when that setting changes (dash.js formDefaultBy). None at present.
DEFAULT_BY: dict = {}
for (_t, _k), (_c, _v) in DEFAULT_BY.items():
    if _k in (TYPES.get(_t, {}).get("fields") or {}):
        TYPES[_t]["fields"][_k] = dict(TYPES[_t]["fields"][_k], default_by=dict(setting=_c, values=dict(_v)))


def default_by(job_type: str, settings: dict) -> dict:
    """The defaults DEFAULT_BY gives the settings not in `settings` (by the value given for the setting they follow)."""
    out = {}
    for (t, k), (c, v) in DEFAULT_BY.items():
        if t == job_type and k not in settings and str(settings.get(c, "")).strip().lower() in v:
            out[k] = v[str(settings[c]).strip().lower()]
    return out
for (_t, _k), _b in BOUNDS.items():
    for _tt, _m in TYPES.items():
        if (_t == "*" or _t == _tt) and _k in (_m.get("fields") or {}):
            _m["fields"][_k] = dict(_m["fields"][_k], bounds=list(_b))


def annotate(described: list[dict]) -> list[dict]:
    """jobspec.describe() output of each job type + the plain-language catalog: every type gets name, group,
    group_order, order, blurb, needs, typical, when (jobguide.WHEN: use_when / skip_when / before / after / pitfalls); every setting and input gets label, help, level, section (and
    choices / free / job_types where set). The code's own help stays as `code_help` (inputs: `doc`). A type, setting
    or input missing here still works, labelled from its name and the code's help. Sorted by `order`."""
    order = _order()
    fallback_gi = GROUP_NAMES.index(FALLBACK_GROUP)
    out = []
    for d in described:
        t = d["type"]
        m = TYPES.get(t, {})
        g, gi, n = order.get(t, (FALLBACK_GROUP, fallback_gi, 1000 + len(out)))
        d = dict(d, name=m.get("name", t), group=g, group_order=gi, order=n,
                 blurb=m.get("blurb", d.get("title", "")), needs=m.get("needs", ""), typical=m.get("typical", ""))
        if t in HIDDEN:
            d.update(hidden=True, hidden_why=HIDDEN[t])
        d["maturity"], d["maturity_why"] = maturity(t)
        from .jobrules import served
        d["rules"] = served(t)                   # the rule book's block per type (jobrules.py; nothing else of it here)
        from .scheduler import RESTART_COPY
        if t in RESTART_COPY:                    # (resumes: a stopped / failed one is never run again as itself)
            d["restart_copy"] = True
        from .scheduler import CPU_JOBS, RESUMABLE, follow_types
        if follow_types(t):                      # (may start beside these input types while they run: `follow`)
            d["follows"] = list(follow_types(t))
            if t in CPU_JOBS:                    # (holds no GPU: may start beside a chain Live feeds, scheduler.beside)
                d["cpu_job"] = True
        if t in RESUMABLE:                       # (a failed / stopped one goes on where it ended: the pages' Resume)
            d["resumable"] = True
        from .jobguide import when
        if when(t):                              # when to run it and when not to (jobguide.py)
            d["when"] = when(t)
        fm = m.get("fields", {})
        sets, left_out = [], False
        from .jobinputs import reference_keys
        refs = reference_keys(t)
        for f in d.get("settings", []):
            if f.get("unsupported"):         # a shared refinement setting this type cannot run with: not on its form
                left_out = True
                continue
            e = fm.get(f["name"]) or dict(label=_label(f["name"]), help=f.get("help", ""), level="advanced",
                                          section="Other")
            sets.append(dict(f, code_help=f.get("help", ""), **e))
            why = HIDDEN_SETTINGS.get(t, {}).get(f["name"])
            if why:                          # a research option that did not help: not drawn, its value carried
                sets[-1].update(level="hidden", hidden_why=why)
            if f["name"] in refs:            # names a job (jobinputs.reference_keys): the form never clears it
                sets[-1]["ref"] = True
            hc = HIDDEN_CHOICES.get(t, {}).get(f["name"])
            if hc and sets[-1].get("choices"):   # rejected choices: off the list, kept for a job that holds one
                sets[-1]["hidden_choices"] = [[c[0], c[1], hc[c[0]]] for c in sets[-1]["choices"] if c[0] in hc]
                sets[-1]["choices"] = [c for c in sets[-1]["choices"] if c[0] not in hc]
        dflt = {x["name"]: x.get("default") for x in sets}
        for x in sets:                       # a WHEN gate reads an empty controlling value as its default (mask "" =
            if x.get("when"):                # auto), as jobspec.when_refusal does
                x["when"] = dict(x["when"], default=dflt.get(x["when"]["setting"]))
        im = m.get("inputs", {})
        ins = []
        for i in d.get("inputs", []):
            e = im.get(i["name"]) or dict(label=_label(i["name"]), help=i.get("doc", ""))
            ins.append(dict(i, **e))
        d["settings"], d["inputs"] = sets, ins
        # the preset cards (web/presets.js): Default, then these; none -> no cards, only "Save as preset…"
        d["presets"] = [dict(name=p["name"], description=p["description"], when=when_of(p),
                             **({"level": p["level"]} if p.get("level") else {})) for p in PRESETS if p["type"] == t]
        d["default_when"] = DEFAULT_WHEN.get(t, DEFAULT_LINE)
        if m.get("sections"):
            d["sections"] = m["sections"]
            if left_out:                    # (settings left out above: no section of only those)
                used = {x.get("section") for x in sets}
                d["sections"] = [x for x in m["sections"] if x["name"] in used]
        from .mdpage import guide_links
        d.update(guide_links(t))                 # its section of the user guides (docs/guide-*.md)
        from .wiki import link_for
        if link_for(t):                          # how it works: its wiki page (math + code)
            d["wiki"] = link_for(t)
        out.append(d)
    return sorted(out, key=lambda x: x["order"])
