# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""What a job takes from its inputs, and what each job holds for others (docs/job-inputs.md).

Every job type declares what its result holds (JobSpec.holds, defaults in HOLDS): "images" (particle images: Extract,
Polish, CtfRefine, Subtract, Select), "poses" (3D orientations and shifts per particle: the refinements, the 3D
classifications, InitialModel, SymExpand, Subtract, ImportParticles), "map", "classes" (several class maps), "mask",
"picks", ... An input of kind "particles" accepts any job holding images or poses: particles *with* their
alignments. resolve_particles turns the job chosen into

    images   the particle images job (an alignment job's own particles, followed through JobSpec.particles_from)
    poses    the job whose poses go with them (the job itself, a Select's classification, a Polish / CtfRefine job's
             refinement, ...) or None
    classes  the 1-based classes of a "job:class" reference

and apply() writes that into the inputs and settings make() takes: particles = the images job, poses = the alignment
job (unless the user gave poses), classes / cls / reference_class from a "job:class". The stored parameters stay what
they were (particles = an image job, poses = an alignment job), so jobs made before keep loading and running.

candidates(), card() and prefill() feed the dashboard's input chooser; suggest_next() its "Next" suggestions.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np

from .project import SET_JOBS, Job, Project, class_table, has_classes
from .jobinputs_core import (  # noqa: F401
    HOLDS, MASK_WRITERS, MASK_FILES, OPTIONAL_HOLDS, KIND_ONLY, AFTER_RUN, PARTICLES_FROM, KIND_HOLDS, NAME_KINDS,
    ALIGNMENT_ORDER, _EXPANDED_SHARED, REFUSED, _TM_REFINE, _SUB_REFINE, _STATE_REFINE, _VT_REFINE, _t, _LATENT_REFINE,
    PICK_POSES_TAKEN, POSE_TYPES_ALL, REFUSED_POSES, refused, Cached, with_holds, fill, _reg, type_holds, holds,
    polish_poses, pathway_poses, _POLISH_POSES, _optional_held, need, HOLD_WORDS, KIND_WORDS, SELECTION_TYPES, TOMO_3D, TOMO_PORT,
    SUBTOMO_3D, SUBTOMO_PORT, _no, holds_text, _lacks, _check_traces, _check_segments, _check_chain_end,
    _check_chain_start, _check_tomo_export, _check_placed, _check_frames, _check_class2d_source, _check_select_source,
    _check_alignment, _check_tilt_link, _check_tomogram_copy, STATE_CHECKS, _a, _instead, PREMULTIPLIED_READERS,
    _premultiply_refusal, input_refusal, LEGACY_REFERENCE_KEYS, REFERENCE_SETTINGS, _REF_KEYS, reference_keys,
    names_job, parse_ref, subset_ref, ref_list, images_of, poses_of, DRAW_FIXED, ab_drew, _im_class_filter,
    _drawn_fixed, drawn_uids, model_input_scope, drawn_from, drawn_select, make_drawn, refinement_behind, resolve_particles, join_list,
    _fields, _truthy, _class_list, _f, resolution, _geometry, _ang, _empty, _uids, _filaments, selection_origin
)
from .jobinputs_apply import (  # noqa: F401
    _many_ref, class_fields_of, KEEPS_CLASSES, separate_frames, frames_text, pooled_models, apply, CLASS_FIELDS,
    EXCLUSIVE, _MASK_WORDS, _label, class_count, classes_2d, check_class_range, _ref_job, _setting_job, check_made
)
from .jobinputs_join import (  # noqa: F401
    JOIN_JOB_INPUTS, joinable, _geom_text, validate_connections, plan_join, _same_join, make_join, undo_join,
    DEFAULT_MAP, MAP_NAMES, MASKED_NAMES, map_class, map_paths, local_resolution_path, map_file
)
from .jobinputs_cards import (  # noqa: F401
    card, _copies, best_class, card_text, candidates, resolve_text, TOMO_POSE_JOBS, _tomo_used, count, family, TIERS,
    recentred_on, newest_alignment, _special, _job_no, _copies_route, _route_class3d, _route_expand, _group_order,
    _route_sites, _route_final, POSELESS, newest_images, prefill
)


# ------------------------------------------------------------------------------------------------ next steps
def _finer_extract(project, j, s: dict, res, add):
    """A 3D map at its particles' Nyquist (e.g. 64 px particles for 2D): extract them again, each re-centred at its
    aligned centre, at a pixel size whose Nyquist is about half the map's resolution (not finer than the
    micrographs'). First among the job's next steps: refining further at this pixel size cannot gain."""
    apix = s.get("apix")
    if not (res and apix):
        return
    ex, mc = project.ancestor(j, "Extract"), project.ancestor(j, "MotionCtf")
    if ex is None or mc is None or not ex.params.get("picks"):
        return
    # the particles' pixel size, not only the job's: an InitialModel (or a refinement with max_res_a) reports its
    # working box's, and a 5.8 A ab initio map of 0.885 A/px particles read as "at the particles' Nyquist (2.89 A/px)",
    # its Next button "extract again" instead of Refine3D (scripts/e2e_bench.py, beta-gal 24 movies)
    pa = min(float(apix), float(project.summary_of(ex).get("apix") or ex.params.get("out_apix") or apix))
    if res > 2.3 * pa:
        return
    mic = float(mc.params.get("apix", 0)) * float(mc.params.get("bin", 1) or 1)
    target = round(res / 4, 2)
    if target < 1.5 * mic:
        target = 0.0                                  # the micrographs' own pixel size (the last step)
    if mic >= 0.98 * pa:                              # nothing finer to cut: the particles are at the micrographs'
        return                                        # pixel size (T20S, 2.85 A at 1.315 A/px, was told to extract
                                                      # again "at the micrographs' 1.31 Å/px")
    settings = {"recenter": j.id}
    if target:                                        # the automatic raw box, saved at about that pixel size
        try:
            from .pipeline import ExtractSettings, box_inputs, box_numbers, nice_box
            raw = box_numbers(ExtractSettings(), **box_inputs(project, project.job(ex.params["picks"])))["src_box"]
            settings["box_px"] = min(raw, nice_box(round(raw * mic / target)))
            target = raw * mic / settings["box_px"]
        except (KeyError, ValueError, TypeError):
            target = 0.0
    add("Extract", {"picks": ex.params["picks"]},
        f"{_ang(res)} is the particles' Nyquist ({pa:.3g} Å/px): extract them again, re-centred, at "
        + (f"{target:.3g} Å/px" if target else f"the micrographs' {mic:.3g} Å/px") + " to refine further",
        settings=settings)


def _image_history(project, j, reg) -> set:
    """The job types that made a refinement's particle images: Polish / CtfRefine, followed back through the
    refinements they corrected, to the extraction."""
    out = set()
    try:
        x = images_of(project, j, reg)
        for _ in range(12):
            out.add(x.type)
            if x.type not in ("Polish", "CtfRefine") or x.params.get("refine") in (None, "", 0):
                break
            x = images_of(project, project.job(parse_ref(x.params["refine"])[0]), reg)
    except (KeyError, ValueError, TypeError):
        pass
    return out


def _sym_from(project, inputs: dict, reg) -> str:
    """The point group of the job a refinement's poses (or reference) come from: its own setting, through Polish /
    CtfRefine / Select to the refinement behind them. "" when none says (C1 stays the form's default)."""
    for k in ("poses", "reference", "particles"):
        ref = inputs.get(k)
        if ref in (None, "", 0):
            continue
        try:
            j = project.job(parse_ref(ref)[0])
            for _ in range(4):
                from .symalign import applied_sym
                sym = applied_sym(project, j, "")
                if sym:
                    return sym
                q = poses_of(project, j, reg)
                if q is None or q.id == j.id:
                    break
                j = q
        except (KeyError, ValueError, TypeError):
            continue
    return ""


def filament_inputs(project, inputs: dict) -> str:
    """The name of the first job among the given inputs whose particles are filament segments ("" if none)."""
    for v in (inputs or {}).values():
        for ref in (v if isinstance(v, (list, tuple)) else [v]):
            if ref in (None, "", 0, "none", "decoy"):
                continue
            try:
                j = project.job(parse_ref(ref)[0])
            except (KeyError, ValueError, TypeError):
                continue
            if _filaments(project, j):
                return j.name
    return ""


def _micrographs_of(project: Project, job):
    """The micrographs job (MotionCtf / Curate) a particle job's picks came from, None if it has no such chain."""
    ex = job if job.type == "Extract" else project.ancestor(job, ("Extract",))
    pid = ex.params.get("micrographs") if ex is not None else None
    return int(pid) if pid not in (None, "", 0) else None


# The plain next steps of a job type: the job goes in as one input of the next type, always, in this order, after
# whatever suggest_next's own rules add (those depend on the result: resolution, warnings, what exists already).
# Inputs: "." = this job, another string = this job's parameter of that name (one of its own inputs); a step with an
# input missing is left out.
FOLLOW = {
    "Curate": (("Pick", {"micrographs": "."}, "pick the micrographs this curation kept"),
               ("DeepPick", {"micrographs": "."}, "pick the kept micrographs with the general learned model, nothing "
                                                   "to train: give the particle diameter"),
               ("ManualPick", {"micrographs": "."}, "pick a few of the kept micrographs by hand to train a picker on")),
    "ReviewPicks": (("Extract", {"picks": "."}, "cut the reviewed picks out of the micrographs"),),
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


def _tomo_latent(project, ref) -> bool:
    """A Modes3D / ModeMaps job over subtomogram particles (tilt stacks; made by an older version)."""
    if ref in (None, "", 0):
        return False
    try:
        from .tomo_modes import is_tomo
        return is_tomo(project, parse_ref(ref)[0])
    except (KeyError, ValueError, TypeError):
        return False


def _follow(j, steps, add):
    for step in steps:                              # (type, inputs, why) or (type, inputs, why, settings)
        t, tmpl, why = step[:3]
        inputs = {k: j.id if v == "." else j.params.get(v) for k, v in tmpl.items()}
        if all(v not in (None, "", 0) for v in inputs.values()):
            add(t, inputs, why, settings=step[3] if len(step) > 3 else None)


def _segments_of(project, j) -> bool:
    """A Class2D of filament segments: traced by a filament picking, or its extraction carries psi priors
    (helspectra.is_filament: a table read, only when the first says no)."""
    if _filaments(project, j):
        return True
    try:
        from .helspectra import is_filament
        return is_filament(project, j)
    except Exception:                               # noqa: BLE001 - a suggestion, never an error
        return False


def _selection_2d(project, j, src, add, reg):
    """The next steps of a selection of 2D classes (src: the Class2D): classify again, extract again re-centred on the
    2D alignment (only the selected particles, another box or pixel size), ab initio 3D, refine where poses or a map
    exist, pick again with a network trained on them."""
    add("Class2D", {"particles": j.id}, "classify the kept particles again, to clean them further")
    try:
        ex = project.ancestor(j, ("Extract",))
    except (KeyError, ValueError):
        ex = None
    if ex is not None and ex.params.get("picks") not in (None, "", 0):
        add("Extract", {"picks": int(ex.params["picks"])},
            f"extract the kept particles again, each re-centred on its 2D alignment in {src.type} {src.id:03d}: another "
            "box or pixel size (e.g. full size for 3D)", settings={"recenter": src.id, "select": j.id})
    add("InitialModel", {"class2d": j.id}, "an ab initio 3D map from the kept 2D classes")
    a = newest_alignment(project, j, reg=reg)
    if a is not None:
        ra = resolution(project.summary_of(a))
        add("Refine3D", {"particles": j.id, "poses": a.id},
            f"refine the kept particles from their poses in {a.type} {a.id:03d}" + (f" ({_ang(ra)})" if ra else ""))
    else:
        maps = [r for r in project.rows.itertuples() if r.status == "finished" and "map" in type_holds(r.type, reg)
                and r.type not in ("Sharpen",)]
        if maps:
            m = max(maps, key=lambda r: r.id)
            add("Refine3D", {"particles": j.id, "reference": int(m.id)},
                f"refine the kept particles against the map of {m.type} {int(m.id):03d} (no poses yet: a global "
                "search first)")
    mic = _micrographs_of(project, j)
    picker = _picker(project, j)
    if picker is not None:                          # 2D classes of a learned picker's own picks: retrain it on them
        add("DeepPick", {"micrographs": mic or picker.params.get("micrographs"), "positives": j.id},
            f"retrain the learned picker {picker.name} on these good particles, the rejected classes (and those "
            "rejected in its earlier rounds) as what to avoid, then pick again: one round per selection of yours",
            title=RETRAIN_TITLE)                     # (trained-picker experiments: +0.01 - +0.14 AP, cleaner picks)
    elif mic is not None:
        add("DeepPick", {"micrographs": mic, "positives": j.id}, "pick again with a network fine-tuned in about a "
            "minute on these good particles (the rejected classes teach it what to avoid): usually many more good "
            "particles than the first pick")


RETRAIN_TITLE = "Retrain picker from this selection"

# The high-resolution route, offered after a refinement and after a CtfRefine / Polish: CtfRefine with every term a
# measurement supports, then Refine3D with the High resolution preset (jobpresets.BUILTIN; EMPIAR-10248 1.88 ->
# 1.76 A, EMPIAR-10446 2.575 -> 2.500 A). A suggestion carries the preset's values as its settings
# (the form shows the preset as chosen) and its name as `preset` (api run(preset=), MCP new_job(preset=)).
HIGHRES_CTF = ("CtfRefine", "Fit every measured term")
# what CtfRefine tests before it applies (said in its suggestions): the optics and the per-micrograph terms by held-out
# half sets (optics_apply heldout, ctflocal); each particle's offset is pulled toward its micrograph's fitted defocus
# plane as far as it is poorly measured (_shrink), and that plane is applied as fitted, with no held-out test
CTF_TESTED = ("the optics and the per-micrograph terms are applied only when a held-out test supports them; each "
              "particle's defocus is pulled toward its micrograph's fitted plane as far as it is poorly measured, and "
              "the plane is applied as fitted")
HIGHRES_REFINE = ("Refine3D", "High resolution")
# Next offers Polish after a Refine3D at this resolution (A) or better. Advice, not a refusal: chooser, make and Next
# accept Polish at any resolution (PolishSettings.min_resolution_a 0). Polish gave no map-model gain at 6.8 - 8.9 A;
# the 4 - 4.5 A gains were scored in the fitted band (records/benchmarks/polish-coarse-maps.md, docs/guide-spa.md)
POLISH_SUGGEST_A = 4.5


def _preset_values(job_type: str, name: str) -> dict | None:
    """A built-in preset's values (jobpresets.BUILTIN), None when it does not exist."""
    import copy

    from .jobpresets import BUILTIN
    p = next((p for p in BUILTIN if p.get("type") == job_type and p.get("name") == name), None)
    return None if p is None else copy.deepcopy(dict(p.get("values") or {}))


def _ctf_refinable(project, j) -> bool:
    """Whether a CtfRefine of a job's particles is worth offering: not negative stain, not micrographs without a CTF
    (MotionCtf / ImportParticles ctf none: CtfRefine refuses them)."""
    from .pipeline_settings import is_stain, no_ctf
    try:
        return not (is_stain(project, j) or no_ctf(project, j))
    except (KeyError, ValueError):
        return True


def _made_settings(project, t: str, inputs: dict, settings: dict, reg) -> dict | None:
    """A suggested CtfRefine / Polish as its job's own make checks it (ctfrefine.suggested_settings,
    polish.polish_refusal - the same code as ctf_refine_job / polish_job, not a copy): the settings to offer (a
    CtfRefine of a map coarser than res_lo_a: res_lo_a widened so the fit band holds frequencies), None when the job
    would be refused (refocused particles, subtracted particles, no movies, ...). Settings that do not convert are
    offered as they are (the form says what is wrong)."""
    from dataclasses import fields

    from .jobspec import coerce
    ref = inputs.get("refine")
    if ref in (None, "", 0):
        return settings
    try:
        cls = reg[t].settings
        s = cls(**coerce(cls, settings))
    except (KeyError, TypeError, ValueError):
        return settings
    try:
        if t == "CtfRefine":
            from .ctfrefine import suggested_settings
            got = suggested_settings(project, ref, s)
            if got is None:
                return None
            if got.res_lo_a != s.res_lo_a:
                return {**settings, "res_lo_a": got.res_lo_a}
            return settings
        from .polish import polish_refusal
        jr, k = parse_ref(ref)
        if k and "cls" in {f.name for f in fields(cls)}:
            from dataclasses import replace
            s = replace(s, cls=int(k))
        return None if polish_refusal(project, jr, s) else settings
    except KeyError:                                # (a job not in the catalog: the make says so)
        return settings


def _picker(project, sel):
    """The DeepPick job a Select of 2D classes retrains (deeppick.picker_of), or None."""
    from .deeppick import picker_of
    try:
        return picker_of(project, sel)
    except Exception:                               # noqa: BLE001 - a suggestion only
        return None


def _selections_of_picks(project, picker) -> list:
    """Finished Selects of 2D classes of a DeepPick job's picks (not the left-out halves), newest first."""
    out = []
    for r in project.rows.itertuples():
        if r.type != "Select" or r.status != "finished":
            continue
        try:
            sj = project.job(int(r.id))
        except (KeyError, ValueError):
            continue
        if sj.params.get("rejected_of") or not sj.params.get("rejected_job"):
            continue
        p = _picker(project, sj)
        if p is not None and p.id == picker.id:
            out.append(sj)
    used = {str(r.params.get("positives")) for r in (project.job(int(x.id)) for x in project.rows.itertuples()
                                                     if x.type == "DeepPick" and x.status != "failed")}
    return sorted((x for x in out if str(x.id) not in used), key=lambda x: -x.id)


def _from_elsewhere(project: Project, picks: Job) -> bool:
    """Picks on micrographs an ImportMicrographs job took from cryoSPARC / RELION (ctf cryosparc / relion)."""
    try:
        mc = project.job(picks.params["micrographs"])
        if mc.type in SET_JOBS:
            mc = project.job(mc.params["micrographs"])
        return mc.params.get("ctf_source") in ("cryosparc", "relion")
    except Exception:                               # noqa: BLE001 - a suggestion only
        return False


def _helical_symmetry_next(project, j, s: dict, add, reg):
    """A finished HelicalSymmetry's next steps: the helical refinement with the symmetry it holds (from the searched
    map's poses, else from its symmetrised map, else from a lattice start of its segments), a mask of its map."""
    from .helindexjob import chosen_of
    from .helsearch import refine_settings
    h = chosen_of(j, s)
    mj = project.job(j.params["map"]) if j.params.get("map") not in (None, "", 0) else None
    sj = project.job(j.params["segments"]) if j.params.get("segments") not in (None, "", 0) else None
    own_map = bool(s.get("rise_a")) and bool(j.find("map.mrc"))
    if h:
        row = dict(rise_a=h["rise_a"], twist_deg=h["twist_deg"], sym=h["sym"])
        why = (f"helical refinement with {row['rise_a']:.3f} Å, {row['twist_deg']:.3f}° ({row['sym']}"
               f"{', the symmetry chosen on this page' if s.get('chosen') else ', the map search' + chr(39) + 's best'}"
               "): the screw imposed every iteration, rise and twist refined")
        rs = refine_settings(row)
        if mj is not None and "poses" in type_holds(mj.type, reg):
            add("Refine3D", {"particles": mj.id, "helix": j.id}, why + f", from the poses of {mj.type} {mj.id:03d}",
                settings=rs)
        elif own_map:
            add("Refine3D", {"reference": j.id, "helix": j.id}, why + ", from this symmetrised map", settings=rs)
        elif sj is not None:
            p = sj if sj.type != "Class2D" else (project.job(sj.params["particles"])
                                                 if sj.params.get("particles") not in (None, "", 0) else None)
            if p is not None:
                add("Refine3D", {"particles": p.id, "poses": "none", "helix": j.id},
                    why + ", from a featureless cylinder carrying this lattice (no map needed; the hand is yours to "
                    "set)", settings=dict(rs, helical_start="lattice"))
    if own_map:
        add("MaskCreate", {"map": j.id}, "a mask of the symmetrised map")


def suggest_next(project: Project, ref, summaries: dict | None = None, limit: int = 6) -> list[dict]:
    """The usual next jobs after a job, from what its result is (resolution, warnings, what exists already), each
    with the inputs to start from and one plain line why: [dict(type, inputs, settings, why, warn?, title?, preset?)].
    The first is the job page's Next button. A row with `preset` carries that built-in preset's values in its settings
    (HIGHRES_CTF / HIGHRES_REFINE: the form opens on them). A row with type "workflow" names a workflow (`workflow`; jobworkflows.apply): its
    inputs are the workflow's slots, its settings per workflow job key."""
    from .symalign import applied_sym                # (every branch below that proposes a refinement reads it)
    reg = _reg()
    project = Cached(project, summaries)
    j = project.job(parse_ref(ref)[0])
    s = project.summary_of(j)
    rows = project.rows
    out = []

    def refused_here(t, inputs):
        """A proposal its own inputs would refuse (input_refusal): left out, as the form would not list it."""
        sp = reg[t]
        for n, v in (inputs or {}).items():
            i = next((x for x in sp.inputs if x.name == n), None)
            for r in (v if isinstance(v, (list, tuple)) else [v]) if i is not None else ():
                if r in (None, "", 0) or r in getattr(i, "special", ()):
                    continue
                try:
                    jr = project.job(parse_ref(r)[0])
                    if input_refusal(project, sp, i, jr, reg):
                        return True
                    if i.kind in ("particles", "poses") and t not in KEEPS_CLASSES and not parse_ref(r)[1] \
                            and separate_frames(project, jr)[0]:
                        return True                 # independent models pooled: apply refuses it
                except (KeyError, ValueError):     # (a job not in the catalog: the make says so)
                    continue
        return False

    def add(t, inputs=None, why="", settings=None, warn=False, title="", preset=""):
        # (one suggestion per type and inputs; one with a built-in preset stands beside the plain one)
        if t in reg and all(x["type"] != t or x["inputs"] != (inputs or {}) or x.get("preset", "") != preset
                            for x in out) and not refused_here(t, inputs):
            pv = _preset_values(t, preset) if preset else {}
            if pv is None:                          # (a preset renamed: no suggestion rather than a wrong one)
                return
            settings = {**pv, **dict(settings or {})}
            if t in ("CtfRefine", "Polish"):        # what the job's own make would refuse: not offered
                settings = _made_settings(project, t, inputs or {}, settings, reg)
                if settings is None:
                    return
            if t == "StatePathway" and _tomo_latent(project, (inputs or {}).get("latent")):
                settings.setdefault("reconstruct", False)     # (its make refuses reconstruct on tilt stacks)
            if t in ("Refine3D", "Reconstruct") and "sym" not in settings:
                sym = _sym_from(project, inputs or {}, reg)
                if sym:                              # the symmetry of the map the poses come from (a D2 ab initio
                    settings["sym"] = sym            # map was refined in C1 by whoever kept the form's default)
            out.append(dict(type=t, inputs=inputs or {}, settings=settings, why=why, warn=warn,
                            **({"title": title} if title else {}),
                            # (preset_keys: the settings holding the preset's own values - the form applies the preset
                            # itself, so it stays the job's preset; the rest are the suggestion's own values)
                            **({"preset": preset, "preset_keys": sorted(k for k in pv if settings.get(k) == pv[k])}
                               if preset else {})))

    res = resolution(s) if s else None
    t = j.type
    if t == "DownloadEMPIAR" and j.status == "finished":
        info = s.get("info") or {}
        if s.get("movies_path"):
            add("Import", {}, f"register the {s.get('n_movies', 0):,} downloaded movies (then Motion & CTF: the pixel "
                "size, voltage, Cs and dose EMPIAR states are filled in for you to check)",
                settings={"movies": s["movies_path"]})
        for e in (info.get("emdb") or [])[:2]:
            add("ImportMap", {}, f"the deposited map {e}, to compare with your own later", settings={"emdb_id": e})
    if t == "ImportMicrographs" and j.params.get("micrographs_job"):
        j = project.job(int(j.params["micrographs_job"]))   # its micrographs: the MotionCtf job it made
        t = "MotionCtf"
    if t == "Import" and j.params.get("made_by"):
        pass                                        # made by ImportParticles / ImportMicrographs with its MotionCtf
    elif t == "Import":
        gains = s.get("gain_files") or []
        if len(gains) == 1:                         # the gain reference Import found beside the movies
            add("MotionCtf", {"movies": j.id}, "correct the beam-induced motion and fit the CTF of every movie (gain "
                f"reference found beside the movies: {os.path.basename(gains[0])})", settings={"gain": gains[0]})
        else:
            add("MotionCtf", {"movies": j.id}, "correct the beam-induced motion and fit the CTF of every movie")
    elif t in ("MotionCtf",):
        add("Pick", {"micrographs": j.id}, "find the particles on the micrographs (blob, or templates later)")
        add("Curate", {"micrographs": j.id}, "leave out micrographs with a poor CTF fit, much drift or thick ice")
        add("DeepPick", {"micrographs": j.id}, "pick with the general learned model, nothing to train: give the particle "
            "diameter")
        add("ManualPick", {"micrographs": j.id}, "pick a few micrographs by hand to train a picker on")
        from .pipeline_settings import given_phase
        if s.get("phase_plate_hint") or given_phase(j.params):     # (failed fits that a phase shift fits:
            add("RefitCtf", {"micrographs": j.id}, "fit the CTF again with each micrograph's phase-plate shift "   # a hint;
                "(phase_plate fit): motion correction is kept, no movie is read",    # imported shifts: refit only so)
                settings={"phase_plate": "fit"})
        else:
            add("RefitCtf", {"micrographs": j.id}, "fit the CTF again with other settings (fit band, defocus range, "
                "Cs, local defocus, junk masking): motion correction is kept, no movie is read")
    elif t == "BestMicrographs" and (s.get("set_micrographs") or 0) > 0:
        add("Pick", {"micrographs": j.id}, "pick again on the best micrographs only (e.g. with templates from these "
                                           "particles' classes)")
        add("ManualPick", {"micrographs": j.id}, "pick a few of the best micrographs by hand to train a picker on")
    elif t == "Starred" and (s.get("in_set") or 0) > 0:
        add("ManualPick", {"micrographs": j.id}, "pick the starred micrographs by hand and train a picker on them")
        add("Pick", {"micrographs": j.id}, "pick only the starred micrographs")
    elif t in ("Pick", "FilamentNet") and float(j.params.get("filament_width_a") or 0) > 0:
        add("Extract", {"picks": j.id}, "cut the filament segments out of the micrographs")
        add("FilamentPick", {"traces": j.id}, "go through the traced filaments by hand: delete wrong ones, draw what "
            "was missed")
        if t == "Pick":
            add("FilamentNet", {"micrographs": j.params.get("micrographs"), "positives": j.id},
                "learn the filaments from these traces and trace again with a network")
        elif j.params.get("positives") or j.params.get("network"):
            add("FilamentNet", {"micrographs": j.params.get("micrographs")}, "trace other micrographs (new ones, "
                "another session's) with this job's trained network: nothing is trained again; on the Live page, "
                "choose this job for the pick stage", settings={"network": j.id})
    elif t == "FilamentPick":
        add("Extract", {"picks": j.id}, "cut the filament segments out of the micrographs")
        add("FilamentNet", {"micrographs": j.params.get("micrographs"), "positives": j.id},
            "learn your filaments and find them on every micrograph")
    elif t in ("Pick", "DeepPick", "ManualPick"):
        sels = _selections_of_picks(project, j) if t == "DeepPick" else []
        if sels:                                    # its picks were extracted, classified and selected: retrain it
            add("DeepPick", {"micrographs": j.params.get("micrographs"), "positives": sels[0].id},
                f"retrain this picker on {sels[0].name}'s good 2D classes, the rejected ones (and those rejected in "
                "earlier rounds) as what to avoid, then pick again", title=RETRAIN_TITLE)
        add("Extract", {"picks": j.id}, "cut the picked particles out of the micrographs")
        add("ReviewPicks", {"picks": j.id}, "go through the picks by hand first: remove junk, add what was missed")
        if t == "DeepPick" and (j.params.get("positives") or j.params.get("network")):
            add("DeepPick", {"micrographs": j.params.get("micrographs")}, "pick other micrographs (new ones, another "
                "session's) with this job's trained network: nothing is trained again; on the Live page, choose this "
                "job for the pick stage", settings={"network": j.id})
        if _from_elsewhere(project, j):             # micrographs imported from cryoSPARC / RELION: picks back there
            add("ExportPicks", {"picks": j.id}, "the picks as particle locations for cryoSPARC / RELION, to extract "
                "them there from the micrographs they came from")
    elif t == "Reconstruct":                        # a map at given poses: refine from them, or post-process it
        add("Refine3D", {"particles": j.id}, "refine from these poses (each half set from its own half map)",
            settings={"sym": str(j.params.get("sym") or "C1").upper()})
        add("Sharpen", {"refine": j.id}, "sharpen the map (B-factor, local resolution) with other settings")
    elif t == "TemplateMatch":                      # its page had no next step at all
        add("Extract", {"picks": j.id}, "cut the matched particles out of the micrographs (they keep their 3D poses)")
        add("PlaceMolecules", {"particles": [str(j.id)]}, "the template drawn at every pick's pose and depth (its own "
            "defocus) on its micrographs, as one 3D scene with a placement check")
        # (no ReviewPicks: REFUSED - a review by hand keeps neither poses nor depths; the threshold is on its page)
    elif t in ("Extract", "Polish", "CtfRefine", "ImportParticles"):
        img = j if t != "ImportParticles" else (project.job(j.params["particles"]) if j.params.get("particles")
                                                else None)
        a = newest_alignment(project, img, reg=reg) if img is not None else None
        if t == "Extract":
            a = recentred_on(project, j, a, reg["Refine3D"].inputs[1].types, reg)
            try:
                tm = project.job(j.params["picks"]) if j.params.get("picks") not in (None, "", 0) else None
            except KeyError:
                tm = None
            if tm is not None and tm.type == "TemplateMatch" and tm.status == "finished":
                add("Refine3D", {"particles": j.id, "poses": tm.id},       # template matches carry 3D poses
                    f"refine from the template-matching poses of TemplateMatch {tm.id:03d}",
                    settings={"sym": str(tm.params.get("sym") or "C1").upper()})
                add("Reconstruct", {"particles": j.id, "poses": tm.id},
                    f"a map at the template-matching poses of TemplateMatch {tm.id:03d} as they are, no refinement: "
                    f"do the poses hold?", settings={"sym": str(tm.params.get("sym") or "C1").upper()})
        mk_route = _copies_route(project, j) if t == "CtfRefine" else None
        if t in ("Polish", "CtfRefine"):
            if mk_route is not None:                # the expansion route: its copies again, refined defocus
                _route_final(project, j, mk_route, add, "the local refinement of the copies again, with the refined "
                             "defocus, from the symmetry expansion's poses")
            else:
                q = poses_of(project, j, reg)
                add("Refine3D", {"particles": j.id},
                    f"refine the {'polished' if t == 'Polish' else 'CTF-refined'} particles, starting from the poses "
                    f"of {q.type} {q.id:03d}" if q is not None else "refine these particles in 3D")
                add(HIGHRES_REFINE[0], {"particles": j.id}, "the high-resolution route's refinement: the "
                    f"{HIGHRES_REFINE[1]} preset (each particle at its 4 best poses, density-modified references, a "
                    "contrast scale per particle, noise spectra per micrograph), at 1.6 to 1.9 times the time of the "
                    "defaults", title="Refine3D, high resolution", preset=HIGHRES_REFINE[1])
        else:
            # extract again FIRST (orange) only when the boxes cannot hold the particle; a box too small for the
            # CTF-spread signal of high-resolution 3D is fine for 2D cleanup: then 2D first, re-extraction later
            p = j.params or {}
            try:
                pk = project.job(p["picks"]) if t == "Extract" and p.get("picks") not in (None, "", 0) else None
            except KeyError:
                pk = None
            size = float((pk.params.get("diameter_a") if pk is not None else 0) or p.get("particle_a") or 0)
            box_a = float(p.get("box_a_used") or 0)
            cut = bool(size and box_a and box_a < size)
            if cut:
                add("Extract", {"picks": p.get("picks")} if p.get("picks") else None,
                    f"the boxes ({box_a:.0f} A) are smaller than the particle ({size:.0f} A) and cut it: extract "
                    f"again with the raw box automatic (set the saved box, e.g. 64 px, to bin for 2D)", warn=True)
            # a plain extraction (not re-centred on an alignment, not of a selection): 2D first - an alignment found
            # for its family was made on particles chosen after 2D, and refining every particle from it takes back
            # what that choice left out (the tutorial's Extract offered "3D refinement" first once Refine3D ran)
            plain = (t == "Extract" and p.get("recenter") in (None, "", 0) and p.get("select") in (None, "", 0)
                     and not (tm is not None and tm.type == "TemplateMatch"))     # (template matches: their poses)
            if plain:
                add("Class2D", {"particles": j.id}, "sort the particles into 2D classes to see what is there and drop "
                                                    "junk")
            if a is not None and a.type in reg["Refine3D"].inputs[1].types:
                add("Refine3D", {"particles": j.id, "poses": a.id},
                    f"refine these particles from the poses of {a.type} {a.id:03d}"
                    + (f" ({_ang(resolution(project.summary_of(a)))})" if resolution(project.summary_of(a)) else "")
                    + ("; every particle of this extraction, also those a 2D selection left out" if plain else ""))
            if not plain:
                add("Class2D", {"particles": j.id}, "sort the particles into 2D classes to see what is there and drop "
                                                    "junk")
            if t == "Extract":
                add("InitialModel", {"class2d": j.id}, "an ab initio 3D map straight from these particles (a random "
                                                       "start, no 2D classes); best on a clean stack")
                if s.get("warnings") and not cut:   # the box holds the particle but not its CTF-spread signal
                    add("Extract", {"picks": p.get("picks")} if p.get("picks") else None,
                        "later, for high-resolution 3D: extract the selected particles again with a larger box ("
                        + str(s["warnings"][0])[:80] + ")")
    elif t == "Class2D":
        add("Select", {"source": j.id}, "keep the good 2D classes (click them in the gallery)")
        if _segments_of(project, j):
            add("HelicalSymmetry", {"segments": j.id}, "these are filament segments: candidate helical symmetries "
                "(rise, twist, point group) from the layer lines of their power spectra and a scan of the class "
                "averages, and choose one")
        add("InitialModel", {"class2d": j.id}, "an ab initio 3D map from these 2D classes")
    elif t == "Select" and j.params.get("rejected_of"):      # the left-out half of a 2D selection: the user's to use,
        return []                                            # never a suggestion (not even Export)
    elif t == "Select":                             # by what the selection was made from
        src = selection_origin(project, j)
        if src is not None and src.type == "Class2D":
            _selection_2d(project, j, src, add, reg)
        elif src is not None and "poses" in holds(project, src, reg) and _copies_route(project, j) is not None:
            mk_ = _copies_route(project, j)
            _route_final(project, j, mk_, add, f"the local refinement of the kept copies in mask {mk_:03d}, from the "
                         "symmetry expansion's poses (the consensus's)")
            _route_class3d(project, j, mk_, add, "the kept copies")
        elif src is not None and "poses" in holds(project, src, reg):
            add("Refine3D", {"particles": j.id}, f"refine the kept particles, from their poses in {src.type} "
                                                 f"{src.id:03d}")
            add("Class3D", {"particles": j.id}, "classify the kept particles in 3D again")
        elif src is not None:                       # particles without poses (a MapScore selection of an extraction)
            add("Class2D", {"particles": j.id}, "sort the kept particles into 2D classes")
            add("InitialModel", {"class2d": j.id}, "an ab initio 3D map straight from the kept particles")
    elif t == "HelicalSymmetry" and j.status == "finished":
        _helical_symmetry_next(project, j, s, add, reg)
    elif t == "HelicalSearch":
        from .helindexjob import chosen_of
        h = chosen_of(j, s) if j.status == "finished" else None
        if h:
            from .helsearch import refine_settings
            row = dict(rise_a=h["rise_a"], twist_deg=h["twist_deg"], sym=h["sym"])
            mj = project.job(j.params["map"]) if j.params.get("map") not in (None, "") else None
            why = (f"helical refinement with {row['rise_a']:.3f} Å, {row['twist_deg']:.3f}° ({row['sym']}"
                   f"{', the symmetry chosen on this page' if s.get('chosen') else ''}): the screw imposed every "
                   "iteration, rise and twist refined")
            if mj is not None and "poses" in type_holds(mj.type, reg):
                add("Refine3D", {"particles": mj.id, "helix": j.id}, why + f", from the poses of {mj.type} "
                    f"{mj.id:03d}", settings=refine_settings(row))
            else:
                add("Refine3D", {"reference": j.id, "helix": j.id}, why + ", from this symmetrised map",
                    settings=refine_settings(row))
        add("MaskCreate", {"map": j.id}, "a mask of the symmetrised map")
    elif t == "HelicalIndex" and j.status == "finished":
        from .helindexjob import chosen_of
        from .helsearch import refine_settings
        h = chosen_of(j, s)
        mj = project.job(j.params["map"]) if j.params.get("map") not in (None, "", 0) else None
        sj = project.job(j.params["segments"]) if j.params.get("segments") not in (None, "", 0) else None
        if h:
            row = dict(rise_a=h["rise_a"], twist_deg=h["twist_deg"], sym=h["sym"])
            why = (f"helical refinement with the chosen {row['rise_a']:.3f} Å, {row['twist_deg']:.3f}° ({row['sym']}; "
                   "the hand is not known from layer lines: the twist's sign is yours to set)")
            rs = refine_settings(row)
            if mj is not None and "poses" in type_holds(mj.type, reg):
                add("Refine3D", {"particles": mj.id, "helix": j.id}, why + f", from the poses of {mj.type} "
                    f"{mj.id:03d}", settings=rs)
            elif sj is not None:
                p = sj if sj.type != "Class2D" else (project.job(sj.params["particles"])
                                                     if sj.params.get("particles") not in (None, "", 0) else None)
                if p is not None:
                    add("Refine3D", {"particles": p.id, "poses": "none", "helix": j.id},
                        why + ", from a featureless cylinder carrying this lattice (no map needed)",
                        settings=dict(rs, helical_start="lattice"))
        if mj is not None:
            add("HelicalSymmetry", {"map": mj.id, "index": j.id}, "score these candidates on the map: each imposed on "
                "it and compared by the symmetrised map's agreement", settings=dict(index_candidates=8,
                                                                                    map_layer_lines=False))
    elif t == "InitialModel":
        _finer_extract(project, j, s, res, add)
        if _filaments(project, j) and not j.params.get("helical_rise_a"):
            add("HelicalSymmetry", {"map": j.id}, "these are filament segments: find the map's helical symmetry "
                                                  "(rise, twist) for a helical refinement")
        if has_classes(j):
            add("Select", {"source": j.id}, "keep the good ab initio classes")
            hs = {"references": [f"{j.id}:{c['cls']}" for c in class_table(s)]} if class_table(s) else {}
            if ab_drew(project, j) and drawn_uids(project, j, reg) is not None:
                hs["search_new"] = True             # every particle it was given, not only those it drew (make_drawn)
            add("HeteroRefine", {"particles": j.id}, "refine every class with its particles sorted among them",
                settings=hs or None)
        if separate_frames(project, j)[0] and class_table(s):   # models in frames of their own: one at a time
            k = best_class(s)
            add("Refine3D", {"particles": f"{j.id}:{k}"}, f"refine model {k} with gold-standard halves (the models "
                "were built independently, each in its own frame: refine them one at a time)")
        if ab_drew(project, j) and drawn_uids(project, j, reg) is not None:   # it drew max_particles at random: all
            n_in = int(s.get("particles_input") or 0)                         # of its input refined (make_drawn)
            add("Refine3D", {"particles": j.id}, "refine the ab initio map with gold-standard halves: every particle "
                f"it was given{f' ({n_in:,})' if n_in else ''}, those it did not use searching all orientations first",
                settings=dict(search_new=True))
        else:
            add("Refine3D", {"particles": j.id}, "refine the ab initio map with gold-standard halves")
    elif t in ("Refine3D", "LocalRefine"):
        sub = {r.type for r in rows.itertuples() if j.id in json.loads(r.inputs) and r.status not in
               ("failed", "cancelled", "deleted")}
        mk_route = _copies_route(project, j) if t == "LocalRefine" else None
        if mk_route is not None:                    # the symmetry-expansion route (wiki symmetry-relaxation)
            _route_class3d(project, j, mk_route, add)
        hist = _image_history(project, j, reg)     # the particle images' own chain, not the whole lineage: a
        polished, ctfd = "Polish" in hist, "CtfRefine" in hist   # template-matched set came from a polished map
        masks = [r for r in rows.itertuples() if r.type == "MaskCreate" and r.status == "finished"
                 and _job_no(json.loads(r.params).get("map")) == j.id]
        _finer_extract(project, j, s, res, add)
        dfs = s.get("directional_fsc") if isinstance(s.get("directional_fsc"), dict) else {}
        cfar = dfs.get("cfar")
        # only where the job itself calls the map anisotropic: not when isotropic half maps at these shells spread as
        # much (noise_null ratio under diagnostics.ANISO_NOISE_RATIO - the r^2-weighted cFAR of isotropic maps reads
        # 0.3-0.5 near low crossings), nor when most cones reach Nyquist ("not measured")
        from .diagnostics import ANISO_NOISE_RATIO
        nn_ = dfs.get("noise_null") if isinstance(dfs.get("noise_null"), dict) else {}
        explained = isinstance(nn_.get("ratio"), (int, float)) and nn_["ratio"] < ANISO_NOISE_RATIO
        unmeasured = isinstance(dfs.get("nyquist_cones"), (int, float)) and dfs["nyquist_cones"] >= 0.5
        if isinstance(cfar, (int, float)) and cfar < 0.5 and not explained and not unmeasured \
                and "RebalanceViews" not in sub:
            add("RebalanceViews", {"particles": j.id}, f"cFAR {cfar:.2f}: the map is worse in some directions "
                "(preferred views). Cap the crowded views, then reconstruct from the rest", warn=True)
        if (t == "Refine3D" and not float(j.params.get("helical_rise_a") or 0) and "HelicalSearch" not in sub
                and "HelicalSymmetry" not in sub and _filaments(project, j)):
            add("HelicalSymmetry", {"map": j.id}, "these are filament segments: find the map's helical symmetry "
                                                  "(rise, twist) for a helical refinement")
        if t == "Refine3D" and j.status == "finished":     # a helical refinement that refined rise and twist: the
            from .helindexjob import refined_of, helix_text    # next refinement takes that symmetry (helix input)
            h_ = refined_of(s)
            if h_ is not None:
                add("Refine3D", {"particles": j.id, "helix": j.id}, f"refine again with the symmetry this job refined "
                    f"({helix_text(h_)}), from its poses")
        dm = bool(res and res <= 4.5 and "DensityModify" not in sub and t == "Refine3D")
        if dm and polished and ctfd:                # the usual chain is done: the final map
            add("DensityModify", {"maps": j.id}, f"density modification of the {_ang(res)} half maps: a clearer map "
                                                 "to build into (cross-validated FSC)")
        if res and res > 4.0:                       # a coarse map: heterogeneity first (the Next button)
            add("Class3D", {"particles": j.id}, f"at {_ang(res)}, sort out heterogeneity (3D classes at these "
                                                "poses) before polishing")
        # CtfRefine at any resolution (no 4 A rule), Polish at POLISH_SUGGEST_A or better (advice): CtfRefine applies its optics and per-micrograph terms
        # only when their held-out tests pass (optics_apply heldout, optics_min_z; the defocus planes are applied as
        # fitted: CTF_TESTED) (MAVS EMPIAR-10031: a CtfRefine of a 4.38 A refinement, then 4.14 A). Not offered:
        # what the job's own make refuses (_made_settings) and stain / ctf none.
        refinable = _ctf_refinable(project, j)
        ctf_next = refinable and "CtfRefine" not in sub
        at = f"this {_ang(res)} map" if res else "this map"
        if ctf_next and not ctfd:                   # CTF-refined particles already: polishing comes first
            add("CtfRefine", {"refine": j.id}, f"per-particle defocus and the beam tilt / magnification against {at} "
                                               f"({CTF_TESTED})")
        lim = POLISH_SUGGEST_A                      # advice only (Polish is not refused for resolution by default)
        if (refinable and res and res <= lim and "Polish" not in sub and not polished
                and t == "Refine3D"):
            add("Polish", {"refine": j.id}, "per-particle motion and dose weights (Bayesian polishing)"
                + (", now that the CTF is refined" if ctfd else f" against {at}"))
        if ctf_next:                                # the high-resolution route (HIGHRES_CTF, then HIGHRES_REFINE); on
            # CTF-refined particles it is the second round itself (its preset holds the defaults' fits and more: one
            # suggestion, so Sharpen stays among the six shown)
            add(HIGHRES_CTF[0], {"refine": j.id}, ("refine the defocus and optics again, " if ctfd else "")
                + f"the high-resolution route: CtfRefine with the {HIGHRES_CTF[1]} preset (also the even aberrations, "
                "the astigmatism per micrograph and the Ewald sphere sign), then Refine3D with the "
                f"{HIGHRES_REFINE[1]} preset ({CTF_TESTED})",
                title="CtfRefine, every measured term", preset=HIGHRES_CTF[1])
        if masks:
            m = masks[-1]
            add("LocalRefine", {"particles": j.id, "mask": int(m.id)}, f"refine the region of mask "
                                                                         f"{int(m.id):03d} on its own")
            add("Subtract", {"particles": j.id, "mask": int(m.id)}, f"subtract everything outside mask "
                                                                      f"{int(m.id):03d} from the particles")
        else:
            add("MaskCreate", {"map": j.id}, "a mask of a region, for focused refinement or subtraction; from the local "
                                             "resolution its most solid or most variable part, or the whole particle "
                                             "with its weak parts kept (the region for Modes3D)")
        if not s.get("sharpened") and "Sharpen" not in sub:
            add("Sharpen", {"refine": j.id}, "sharpen the map and measure its local resolution")
        g_ = applied_sym(project, j)
        if g_ not in ("", "C1") and not _special(project, j, reg):
            if "SymExpand" not in sub:
                add("SymExpand", {"poses": j.id}, f"symmetry expansion: every particle once per {g_} copy, then a "
                                                  f"local refinement of one subunit in a mask of it", settings={"sym": g_})
            if "SubParticles" not in sub:
                add("SubParticles", {"poses": j.id}, f"localized reconstruction: one part of the {g_} particle (a "
                                                     f"vertex, a subunit, a bound protein) per symmetry copy, as "
                                                     f"particles of its own")
            if t == "Refine3D" and not s.get("sym_relax"):
                add("Refine3D", {"particles": j.id, "reference": j.id},
                    f"relax the {g_} symmetry: refine with it, then without it, so a subunit that differs takes its "
                    f"own place in each particle", settings={"sym": g_, "sym_relax": True},
                    title="Refine3D, symmetry relaxed")
        if dm:
            add("DensityModify", {"maps": j.id}, "density modification of the half maps: a clearer map to build into")
        if mk_route is not None:
            _route_final(project, j, mk_route, add, "the last local refinement of these copies: each copy at its 4 best "
                         "poses, density-modified references of the region, a contrast scale per particle")
        else:
            add("Class3D", {"particles": j.id}, "3D classes at these poses: conformations, partial occupancy")
            add("HeteroRefine", {"particles": j.id}, "heterogeneous refinement: several maps, particles re-aligned to "
                                                     "each")
            add("Refine3D", {"particles": j.id}, "refine again from these poses (e.g. with symmetry, local "
                                                 "regularisation, a bigger box)")
        if "Sieve" not in sub:
            add("Sieve", {"refine": j.id}, "particle sieve: remove the worst share in rounds while "
                                           "the map in one mask gets better")
        if "BestMicrographs" not in sub and t == "Refine3D":
            add("BestMicrographs", {"particles": j.id}, "which micrographs gave these particles: the best n with the "
                                                        "resolution they reach, the features of good micrographs, and "
                                                        "the ones to purge")
    elif t == "Sieve":                              # the kept particles: refine them; the map as it is
        add("Refine3D", {"particles": j.id}, "refine the kept particles from these poses (each half set from its own "
                                             "half map)", settings={"sym": applied_sym(project, j)})
        if j.status == "finished":                  # the same and Sharpen as one workflow (type "workflow", named);
            from .jobworkflows import SIEVE_TAIL, UNATTENDED     # first after the unattended workflow's own Sieve
            out.insert(0 if j.params.get("workflow") == UNATTENDED else len(out), dict(
                type="workflow", workflow=SIEVE_TAIL, inputs={"sieve": j.id},
                settings={"refine": {"sym": applied_sym(project, j)}}, title=f"Workflow: {SIEVE_TAIL}",
                why="refine the kept particles from these poses and sharpen the map, both queued at once"))
        if not s.get("sharpened"):
            add("Sharpen", {"refine": j.id}, "sharpen the kept particles' map (B-factor, local resolution)")
        if _ctf_refinable(project, j):
            add("CtfRefine", {"refine": j.id}, "refine the kept particles' defocus against these half maps")
    elif t in ("HeteroRefine", "Class3D", "ModeMaps", "StatePathway"):
        k = best_class(s)
        add("Select", {"source": j.id}, "keep the good classes (click them in the gallery)")
        mk_route = _copies_route(project, j) if t == "Class3D" else None
        if k and mk_route is None:
            row = next(c for c in class_table(s) if int(c["cls"]) == k)
            add("Refine3D", {"particles": f"{j.id}:{k}"},
                f"refine class {k} on its own ({row.get('particles', 0):,} particles"
                + (f", {_ang(resolution(s, k))}" if resolution(s, k) else "") + ")")
            if _ctf_refinable(project, j):          # (any resolution, as after a refinement)
                add("CtfRefine", {"refine": f"{j.id}:{k}"}, f"per-particle defocus of class {k}'s particles against "
                                                            f"its half maps ({CTF_TESTED})")
        if t == "Class3D":
            _route_sites(project, j, s, add, applied_sym)
        if t == "ModeMaps" and s.get("kind") == "bins":
            add("ModelMorph", {"frames": j.id}, "an atomic model fitted into each bin's map in turn (the motion as models)")
        if t == "StatePathway" and len(s.get("route") or []) >= 2:
            add("ModelMorph", {"frames": j.id}, "an atomic model fitted into each state's reconstruction in the route's "
                                                "order: what changes from state to state, with a noise floor")
        if t == "ModeMaps" and s.get("kind") in ("path", "series"):
            add("ModelMorph", {"frames": j.id}, "an atomic model fitted into each frame in turn: a multi-model file, "
                                                "per-residue displacement, rigid bodies and hinges")
    elif t == "Sharpen":                          # from what the sharpening found: a curved Guinier plot, a wide
        rid = j.params.get("refine")                # spread of local resolution, a map to build into
        masks = [r for r in rows.itertuples() if r.type == "MaskCreate" and r.status == "finished"
                 and rid is not None and _job_no(json.loads(r.params).get("map")) == int(rid)]
        g = s.get("guinier_fit") if isinstance(s.get("guinier_fit"), dict) else {}
        if rid is not None and "b_lower" in g and "b_upper" in g and not float(j.params.get("b_factor") or 0) \
                and any(str(w).startswith("curved Guinier") for w in s.get("warnings") or []):
            b = round((g["b_lower"] + g["b_upper"]) / 2)
            ba = s.get("b_factor_auto", s.get("b_factor"))
            # an automatic B already between the two: the midpoint is (about) what it used - no new job to suggest
            if ba is None or not min(g["b_lower"], g["b_upper"]) <= float(ba) <= max(g["b_lower"], g["b_upper"]):
                add("Sharpen", {"refine": int(rid)}, f"the Guinier plot is curved (B {g['b_lower']:.0f} Å² at lower, "
                    f"{g['b_upper']:.0f} Å² at higher resolution): sharpen again with B {b} Å², between the two",
                    settings={"b_factor": float(b)}, warn=True)
        lr = s.get("local_resolution") if isinstance(s.get("local_resolution"), dict) else {}
        spread = (lr.get("p95_a") or 0) - (lr.get("median_a") or 0)
        local = rid is not None and masks and "poses" in type_holds(project.job(rid).type, reg)
        if local and spread > max(1.5, 0.4 * (lr.get("median_a") or 0)):
            m = masks[-1]                           # a weak region: refine it on its own first
            add("LocalRefine", {"particles": int(rid), "mask": int(m.id)},
                f"local resolution goes from {lr['median_a']:.1f} Å (median) to {lr['p95_a']:.1f} Å: refine the region "
                f"of mask {int(m.id):03d} on its own")
        if res and res <= 4.5 and rid is not None:
            add("DensityModify", {"maps": j.id}, f"density modification of the {_ang(res)} half maps: a clearer map "
                                                 "to build into (cross-validated FSC)")
        add("FitModel", {"map": j.id}, "fit an atomic model (a PDB id or file) into the sharpened map")
        add("ModelFromSequence", {"map": j.id}, "build a model from the sample's sequences: AlphaFold DB domains "
                                                "placed in the map, then refined")
        add("Structor", {"map": j.id}, "build a model from the map alone: chains traced by networks, the sample's "
                                       "sequences threaded on (or none), refined")
        if local:
            m = masks[-1]
            add("LocalRefine", {"particles": int(rid), "mask": int(m.id)},
                f"refine the region of mask {int(m.id):03d} on its own, from the poses of "
                f"{project.job(rid).type} {int(rid):03d}")
            add("Subtract", {"particles": int(rid), "mask": int(m.id)}, f"subtract everything outside mask "
                                                                        f"{int(m.id):03d} from the particles")
        elif rid is not None:
            add("MaskCreate", {"map": rid}, "a mask of a region, for focused refinement or subtraction")
        add("ModelValidate", {"map": j.id}, "compare an atomic model with the map (FSC, Q-scores)")
    elif t == "SymExpand" and j.status == "finished":     # the copies: a focused refinement of one subunit
        q_ = project.job(j.params["poses"]) if j.params.get("poses") not in (None, "", 0) else None
        masks = [r for r in rows.itertuples() if r.type == "MaskCreate" and r.status == "finished"
                 and q_ is not None and _job_no(json.loads(r.params).get("map")) == q_.id]
        if masks:
            m = masks[-1]
            add("LocalRefine", {"particles": j.id, "mask": int(m.id)},
                f"refine the subunit in mask {int(m.id):03d} in every copy (C1)", settings={"sym": "C1"})
        elif q_ is not None:
            add("MaskCreate", {"map": q_.id}, f"a mask of one subunit on the map of {q_.type} {q_.id:03d} (copy 1 "
                                              f"of every particle shows the subunit where the map has it), for a local "
                                              f"refinement of it in every copy")
    elif t == "MaskCreate":
        rj = project.job(j.params["map"]) if j.params.get("map") not in (None, "") else None
        if rj is not None and rj.type == "Sharpen" and rj.params.get("refine") not in (None, "", 0):
            rj = project.job(rj.params["refine"])   # a mask of a sharpened map: the refinement behind it
        if rj is not None and "poses" in type_holds(rj.type, reg):
            add("LocalRefine", {"particles": rj.id, "mask": j.id}, f"refine the masked region on its own, from the "
                                                                  f"poses of {rj.type} {rj.id:03d}")
            add("Subtract", {"particles": rj.id, "mask": j.id}, "subtract everything outside the mask")
            add("Class3D", {"particles": rj.id}, "3D classes focused on the mask (set the mask in the form)")
            ex_ = [r for r in rows.itertuples() if r.type == "SymExpand" and r.status == "finished"
                   and _job_no(json.loads(r.params).get("poses")) == rj.id]
            if ex_:
                add("LocalRefine", {"particles": int(ex_[-1].id), "mask": j.id},
                    f"refine the masked subunit in every symmetry copy of SymExpand {int(ex_[-1].id):03d} (C1)",
                    settings={"sym": "C1"})
    elif t in ("ImportMap", "VolumeTools"):         # a map with no particles of its own
        if t == "ImportMap" and "model" in holds(project, j, reg):     # a PDB entry's map and model
            add("RefineModel", {"map": j.id, "model_job": j.id}, "refine the entry's model against its map (GPU, "
                "restraints, one bounded B per residue; alternate conformers: each residue's main one refined)",
                settings={"conformer": "auto"})
            add("ModelValidate", {"map": j.id, "model_job": j.id}, "validate the entry's model against its map: FSC, "
                "Q-scores, geometry")
        add("Refine3D", {"reference": j.id}, "refine particles against this map (choose the particles)")
        if "halves" in holds(project, j, reg):
            add("Sharpen", {"refine": j.id}, "sharpen its half maps and measure the local resolution")
            add("DensityModify", {"maps": j.id}, "density modification of its half maps")
        add("MaskCreate", {"map": j.id}, "a mask from this map")
        if t == "ImportMap":
            add("VolumeTools", {"map": j.id}, "flip the hand, resample, or align it onto another map")
        add("FitModel", {"map": j.id}, "fit an atomic model (a PDB id or file) into the map")
        add("ModelFromSequence", {"map": j.id}, "build a model from the sample's sequences: AlphaFold DB domains "
                                                "placed in the map, then refined")
        add("Structor", {"map": j.id}, "build a model from the map alone: chains traced by networks, the sample's "
                                       "sequences threaded on (or none), refined")
        add("ModelValidate", {"map": j.id}, "compare an atomic model with the map (FSC, Q-scores)")
        add("Projections", {"map": j.id}, "2D projections of the map: views, or templates for picking")
    elif t == "Projections" and j.status == "finished" and not j.params.get("ctf"):
        mics = [r for r in rows.itertuples() if r.status == "finished" and r.type == "MotionCtf"]
        if mics:                                    # (volproj.template_images: Pick takes the projections as templates)
            add("Pick", {"micrographs": int(mics[-1].id)}, "pick with these projections as templates (set the "
                "particle diameter)", settings={"templates": j.id})
    elif t == "RefineModel" and j.params.get("map") not in (None, ""):
        # the class of a classification's map the model was refined in (cls; 0: the largest): carried on
        mcls = {"cls": int(j.params["cls"])} if int(j.params.get("cls") or 0) else {}
        add("ModelValidate", {"map": j.params["map"], "model_job": j.id},
            "validate the refined model against the map: FSC, Q-scores, geometry", settings=mcls)
        add("ModelMap", {"model_job": j.id, "grid": j.params["map"]}, "a map of the refined model on the map's grid")
        add("Interfaces", {"model_job": j.id}, "the interfaces between its chains: buried area, H-bonds, salt bridges")
        add("LigandReport", {"models": [j.id]}, "the evidence for each bound ligand: local resolution, Q, omit density, a verdict")
        add("UnexplainedDensity", {"model_job": j.id}, "density the model does not explain: difference-map blobs tested on the half maps")
    elif t in ("FitModel", "ModelFromSequence", "Structor") and j.params.get("map") not in (None, ""):
        mcls = {"cls": int(j.params["cls"])} if int(j.params.get("cls") or 0) else {}     # (as RefineModel's above)
        add("RefineModel", {"map": j.params["map"], "model_job": j.id}, "refine the fitted model flexibly against the map (GPU, restraints, one bounded B per residue)",
            settings=mcls)
        add("ModelValidate", {"map": j.params["map"], "model_job": j.id},
            "how well the placed model agrees with the map: FSC, Q-scores per residue, geometry", settings=mcls)
        add("ModelMap", {"model_job": j.id, "grid": j.params["map"]}, "a map of the fitted model on the map's grid "
                                                                      "(a reference or template)")
        add("Interfaces", {"model_job": j.id}, "the interfaces between its chains: buried area, H-bonds, salt bridges")
        add("LigandReport", {"models": [j.id]}, "the evidence for each bound ligand: local resolution, Q, omit density, a verdict")
        add("UnexplainedDensity", {"model_job": j.id}, "density the model does not explain: difference-map blobs tested on the half maps")
    if t == "TomoImport" and j.status == "finished" and s.get("micrographs"):
        # what came along decides the first step (the page's route line says the same): an aligned import goes to the
        # tomograms, tilt images without an alignment to Align - not motion correction of movies it does not have
        if s.get("aligned"):
            add("TomoReconstruct", {"tilts": j.id}, "reconstruct the tomograms: the images, CTF and alignment came "
                                                    "along with the import")
        add("TomoAlign", {"tilts": j.id}, "align the tilt series" + (" again (the imported alignment is used as it is "
                                                                     "otherwise)" if s.get("aligned") else ""))
    if not (t == "TomoImport" and s.get("micrographs") and not s.get("movies")):   # (no movies: no motion correction)
        _follow(j, FOLLOW.get(t, ()), add)
    if t == "Denoise" and j.params.get("tomograms") not in (None, "", 0):
        add("TomoPick", {"tomograms": j.id}, "pick the particles in the denoised tomograms (template matching, blobs, "
                                             "spheres, filaments; Extract tilt stacks cuts them from the tilt images)")
        add("TomoHandPick", {"tomograms": j.id}, "pick by hand on the denoised tomograms")
        add("MembraneSegment", {"tomograms": j.id}, "find the membranes in the denoised tomograms")
    if t == "TomoDewedge":
        add("TomoPick", {"tomograms": j.id}, "pick the particles in the wedge-filled tomograms")
        add("TomoHandPick", {"tomograms": j.id}, "pick by hand on the wedge-filled tomograms")
        add("MembraneSegment", {"tomograms": j.id}, "find the membranes in the wedge-filled tomograms")
    # ParticleSets (join / split / filter particles): its own next steps, and offered after an extraction or a selection
    if t == "ParticleSets":
        add("Class2D", {"particles": j.id}, "sort these particles into 2D classes")
        if j.params.get("poses") not in (None, "", 0):
            add("Refine3D", {"particles": j.id}, "refine them from the poses they kept (and their half sets)")
        else:
            add("Refine3D", {"particles": j.id}, "refine them against a map (choose the reference)")
        if j.params.get("subsets"):
            add("Class2D", {"particles": f"{j.id}:1"}, "sort subset 1 into 2D classes (job:k names subset k)")
    elif t in ("Extract", "Select") and not j.params.get("rejected_of") and "ParticleSets" in reg:
        out = out[:limit - 2]
        add("ParticleSets", {"particles": [str(j.id)]}, "join them with other particles, filter them by their values, "
                                                         "take a random subset or split them")
    if out and t in EXPORT_AFTER and "ExportParticles" in reg:
        out = out[:limit - 1]               # (a last suggestion, always listed)
        add("ExportParticles", {"particles": j.id}, "these particles as RELION 5 files (tilt stacks), with the import "
            "commands" if t == "TomoRefine3D" else "these particles as RELION / cryoSPARC files, with the import commands")
    return out[:limit]


# ------------------------------------------------------------------------------------------------ map resolution
def _import_finds_resolution(p: dict) -> bool:
    """Whether an ImportMap still to run will have a resolution: given, from its half maps' FSC (given, or an EMDB
    entry's deposited half maps) or a PDB entry's reported one (importmap.run's order)."""
    return bool(float(p.get("resolution_a") or 0) > 0 or p.get("half1") or p.get("pdb_id")
                or (p.get("emdb_id") and p.get("emdb_halves", True)))


def map_resolution(project: Project, map_in, cls: int = 0):
    """The resolution (A) a model job's map has, read without loading the map: a map job's as the run reads it
    (`resolution` of its summary; the class of "job:class", else cls, else the job's main class - map_paths). True for
    a job still to run that will report one (a refinement; an ImportMap given a resolution, half maps, an EMDB entry
    with half maps or a PDB entry), None when none is known: no map job (a map file carries none), a finished job
    without one, an ImportMap of a plain map file."""
    if map_in in (None, "", 0):
        return None
    j, k = project.job(parse_ref(map_in)[0]), parse_ref(map_in)[1]
    if j.status != "finished":
        return True if j.type != "ImportMap" or _import_finds_resolution(j.params or {}) else None
    return resolution(project.summary_of(j), map_paths(j, int(k or cls or 0), project)["cls"])


def map_name(project: Project, map_in, cls: int = 0, map_path: str = "") -> str:
    """The map in words for a message: the job (and class), or the file's name."""
    if map_in in (None, "", 0):
        return os.path.basename(str(map_path or "")) or "the map"
    j, k = project.job(parse_ref(map_in)[0]), parse_ref(map_in)[1]
    c = int(k or cls or 0)
    return j.name + (f" class {c}" if c and has_classes(j) else "")


def need_resolution(project: Project, map_in, resolution_a, cls: int = 0, map_path: str = ""):
    """A model job that cannot run without its map's resolution (Structor, RefineModel, Model from sequence traced by
    Structor) is refused when it is made, not after it queued and loaded the map: no resolution_a and none known for
    the map (map_resolution). Raises ValueError."""
    if resolution_a and float(resolution_a) > 0:
        return
    if not map_resolution(project, map_in, cls):
        raise ValueError(f"The resolution of {map_name(project, map_in, cls, map_path)} is not known: enter the map's "
                         "resolution (resolution_a).")


# the job types refused at make without a known resolution (need_resolution); ModelFromSequence only with source
# structor (the form checks the setting)
NEEDS_RESOLUTION = ("Structor", "RefineModel", "ModelFromSequence")


def form_resolution(project: Project, job_type: str, inputs: dict) -> dict | None:
    """For the job form (/api/project/context): {known: the map input's resolution (A), true (a job still to run that
    will report one) or null, map: the map in words}; None for other types or without a map input (a map file
    carries no resolution: the form then asks for resolution_a)."""
    if job_type not in NEEDS_RESOLUTION:
        return None
    ref = (inputs or {}).get("map")
    if ref in (None, "", 0, "0", "none"):
        return None
    try:
        r = map_resolution(project, ref)
        return dict(known=r if r is True or r is None else round(float(r), 2), map=map_name(project, ref))
    except (ValueError, KeyError):
        return None
