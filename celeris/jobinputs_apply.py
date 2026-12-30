# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""apply(): the resolved inputs written into what make() takes, and what was asked (check_made: class ranges,
exclusive settings).
Moved from jobinputs.py; celeris.jobinputs re-exports every name.
"""
from __future__ import annotations

import dataclasses
import re

import numpy as np

from .jobrules import (CLASS_BY_PARTICLES, IMPLIED_MAP, NO_INHERITED_POSES, START_MAP_INPUTS,  # noqa: F401
                       TEMPLATE_CLASS_JOBS)
from .project import SET_JOBS, Job, Project, class_table, has_classes
from .jobinputs_core import (
    refused, _reg, type_holds, holds, TOMO_3D, input_refusal, parse_ref, subset_ref, ref_list, images_of, poses_of,
    poses_inherited, POSES_FROM, poses_ranked, poses_classes, poses_candidates,
    drawn_from, drawn_uids, refinement_behind, resolve_particles, _fields, _truthy, _class_list, _uids,
    whole_class2d_of
)


def _many_ref(project: Project, spec, i, r):
    """A list connection as a canonical job[:class] or an explicitly allowed special value."""
    if r in i.special:
        return r
    if r in (None, "", 0, "0", "none"):
        return None
    if getattr(i, "files", False) and str(r).lower().endswith((".mrc", ".map", ".mrc.gz", ".map.gz")):
        return str(r)                               # a map file, as given (the job reads it)
    jr, k = parse_ref(subset_ref(project, r))
    j = project.job(jr)
    why = input_refusal(project, spec, i, j)
    if why:
        raise ValueError(why)
    if k and not has_classes(j):
        raise ValueError(f"{j.name} has no classes (asked for class {k})")
    if k:
        check_class_range(project, spec, i.name, [k], j)
    elif i.name == "references" and has_classes(j):
        raise ValueError(f"{spec.type}: {j.name} has {class_count(project, j) or 'several'} class maps: add the "
                         f"class you mean as a reference ({j.id}:1, {j.id}:2, ...: its class cards)")
    return f"{j.id}:{k}" if k else str(j.id)


# ------------------------------------------------------------------------------------------------ apply to make()
def class_fields_of(i) -> tuple:
    """The settings a "job:class" reference on input i writes its class into (the first the job's settings have)."""
    if i.kind == "helix":                   # (a helical symmetry: no class field)
        return ()
    return {"particles": ("classes", "cls"), "poses": ("classes",)}.get(
        i.kind, ("reference_class",) if i.name == "reference" else (f"{i.name}_class", "cls") if i.kind == "map"
        else (f"{i.name}_class", "cls", "reference_class", "classes"))


# job types that keep the classes of their poses apart (each class with its own map, or the class carried per row),
# so the models of an InitialModel built independently may come together there; every other job taking poses puts
# all its particles into one frame (separate_frames)
KEEPS_CLASSES = ("HeteroRefine", "Subtract", "SymExpand", "ExportParticles", "ParticleSets", "Select")


def separate_frames(project: Project, q: Job | None) -> tuple[int, Job | None]:
    """(M, the job) when the poses of job q are of M > 1 classes that are each in a frame of their own: an InitialModel
    whose models were built independently (mapframe.independent_models: n_models > 1, seeds "independent", no relaxed
    symmetry - every model from its own share of the 2D classes and its own random orientations, never aligned to each
    other: abinitio.run's independent_models), or a HeteroRefine / Class3D whose classes mapframe gives no common
    frame (a search of every orientation against references in different frames, helical classes); q may also be a
    SymExpand or Subtract of it (each row keeps its class).
    Else (0, None). Which classes may be pooled: pooled_frames."""
    from . import mapframe
    j = q
    for _ in range(6):                            # (through the jobs that carry each row's class with its poses)
        if j is None or j.type not in ("SymExpand", "Subtract") or j.params.get("poses") in (None, "", 0):
            break
        j = project.job(parse_ref(j.params["poses"])[0])
    if j is None:
        return 0, None
    p = j.params or {}
    if j.type == "InitialModel":
        return (int(p.get("n_models") or 1), j) if mapframe.independent_models(p) else (0, None)
    if j.type in ("HeteroRefine", "Class3D") and has_classes(j):
        try:
            if mapframe.frame(project, j, 0) is not None:
                return 0, None
            n = class_count(project, j) or len(p.get("references") or ())
            ids = [mapframe.frame(project, j, k) for k in range(1, n + 1)]
            if n > 1 and (None in ids or len(set(ids)) > 1):    # (a class of no known frame: one of its own)
                return n, j
        except Exception:                       # noqa: BLE001 - not known: as before, no refusal
            return 0, None
    return 0, None


def local_frames_differ(project: Project, im: Job, used, refs) -> bool:
    """Whether a HeteroRefine without global search - every reference scored at each particle's one pose - would
    score poses of im (a job with a frame per class) against a map in another frame: the classes used are in more than
    one frame (or one not known), or a reference is not in the frame of the one class used."""
    from . import mapframe
    used = [int(c) for c in used]
    if not used or pooled_frames(project, im, used):
        return True
    f = mapframe.frame(project, im, used[0])          # (pooled_frames: every class used is in this one frame)
    rs = [str(r).strip() for r in (refs if isinstance(refs, (list, tuple)) else ref_list(refs) if refs else ())]
    for r in rs:
        try:
            g = mapframe.frame_of_file(project, r) if r.lower().endswith(MAP_EXT) else \
                mapframe.frame(project, *mapframe._ref(project, r))
        except (KeyError, ValueError, TypeError):
            g = None
        if not mapframe.same_frame(f, g):
            return True
    return False


def pooled_frames(project: Project, im: Job, used) -> bool:
    """Whether the classes used of a job with a frame per class (separate_frames) are in more than one frame (a class
    of unknown frame counts as its own): their poses cannot go into one map."""
    from . import mapframe
    used = [int(c) for c in used]
    if len(used) < 2:
        return False
    ids = [mapframe.frame(project, im, c) for c in used]
    return None in ids or len(set(ids)) > 1


def frames_text(im: Job, models) -> str:
    """Why the particles of several classes in frames of their own (independent ab initio models, classes searched
    against references in different frames) cannot share one map, and what to choose."""
    ks = ", ".join(str(int(m)) for m in models)
    if im.type != "InitialModel":
        return (f"the classes of {im.name} searched every orientation against references in different frames, so the "
                f"poses of classes {ks} do not describe one map - choose one class (its class card where the job takes "
                f"one, else a Select of that class), or classes of one reference")
    return (f"the models of {im.name} were built independently (n_models {im.params.get('n_models')}, seeds "
            f"\"independent\"): each has its own frame and hand, so the poses of models {ks} do not describe one map - "
            f"choose the class of one model (its class card where the job takes one, else a Select of that class)")


def pooled_models(project: Project, images: Job | None, q: Job, classes=()) -> list[int]:
    """The 1-based models of an InitialModel (or a SymExpand of one) whose particles a job reads at the poses of q:
    those of the images job (all of q's when None), only these classes when given."""
    try:
        d = project.table(q, "particles").read(["uid", "cls"])
    except (OSError, ValueError, KeyError):
        return []
    if "cls" not in d:
        return []
    u, c = np.asarray(d["uid"], np.int64), np.asarray(d["cls"], np.int64) + 1
    if classes:
        keep = np.isin(c, np.asarray([int(x) for x in classes], np.int64))
        u, c = u[keep], c[keep]
    if images is not None and images.id != q.id:
        a = _uids(project, images)
        if a is not None:
            c = c[np.isin(u, a)]
    return sorted(int(x) for x in np.unique(c))


def zero_class(spec, i, v) -> None:
    """Refuses an explicit class 0 ("25:0"): classes are numbered from 1, and parse_ref reads 0 as no class at all -
    the whole job would be taken."""
    if isinstance(v, str) and re.fullmatch(r"\s*[^:\s]+:\s*0+\s*", v):
        raise ValueError(f"{spec.type}: {i.name} = {v.strip()}: class numbers start at 1 (no class 0); give the job "
                         f"alone for all of its particles")


def _pending_model_input(project: Project, q: Job, pj: Job, reg: dict | None = None) -> bool:
    """A refinement made on InitialModel q, from particles and not run yet, whose input is a job still to run with
    fewer particles than the images job behind it (a refinement, classification ...: not the images job itself), the
    particles bound to that images job (pj): which particles q was given is known only when it runs (drawn_uids None),
    so make_drawn made no Select of them. With or without a cap: one may be set by editing q while it is queued
    (scheduler.edit_job does not revisit the refinements queued on it). Uncapped, search_new at run takes only the
    particles of q's input without a pose in q (model_input_scope): none, unless q left some of its input out (its
    own duplicate removal, a micrograph made again), which then join searching all orientations first. Not for a
    whole Class2D made on the images job itself (no classes chosen): it holds every particle of that job, not a subset,
    and is left as for q on the images job (as before: the refinement takes what q drew)."""
    if q.type != "InitialModel" or q.status == "finished" or str(q.params.get("start") or "").lower() != "particles" \
            or q.params.get("select") not in (None, "", 0) or q.params.get("class2d") in (None, "", 0):
        return False
    try:
        im = images_of(project, q, reg)
        c = project.job(q.params["class2d"])
        if pj.id != im.id or c.id == im.id or drawn_uids(project, q, reg) is not None:
            return False
        if whole_class2d_of(project, q, c, im):
            return False                            # (every particle of the images job, not a subset of it)
        return True
    except (ValueError, KeyError, OSError):
        return False


def _helical_hetero(spec, st: dict) -> bool:
    """A HeteroRefine with helical classes (a rise set): its make refuses search_new (jobs_hetero)."""
    if spec.type != "HeteroRefine":
        return False
    v = st.get("helical_rise_a")
    try:
        return any(float(x or 0) > 0 for x in (v if isinstance(v, (list, tuple)) else (v,)))
    except (TypeError, ValueError):
        return False


def pending_class(c: Job, ks) -> None:
    """InitialModel on 3D classes ks of a classification c still to run: refused (check_made, and an edit of a queued
    InitialModel's classes: scheduler._initial_model_classes) - which particles a class holds is known only then, and a
    refinement queued on the ab initio would be made on the whole images job behind it."""
    if ks and has_classes(c) and c.status != "finished":
        raise ValueError(f"InitialModel: {c.name} has not finished: which particles its class "
                         f"{', '.join(map(str, ks))} holds is known only then. Make the ab initio once it has "
                         f"finished, or take all of its particles")


def pose_source(project: Project, chosen: Job, images: Job, stored, reg: dict | None = None) -> int:
    """The `poses_from` setting of a job that takes no poses but passes them on (Class2D): the alignment job chosen
    as its particles (stored as that job's particle images, so the link would be lost); with the images job itself
    given (a rerun, a copy, an edit: `stored` is the value the job had), the stored job while its particle images
    are still these, else 0 - other particles were chosen."""
    h = type_holds(chosen.type, reg)
    if chosen.id != images.id and "poses" in h and "images" not in h:
        return chosen.id
    try:                                         # (only a job that holds 3D poses: another 2D classification of
        q = project.job(parse_ref(stored)[0]) if stored not in (None, "", 0, "0") else None   # the same images is not one)
        return q.id if q is not None and "poses" in holds(project, q, reg) \
            and images_of(project, q, reg).id == images.id else 0
    except (KeyError, ValueError, TypeError):
        return 0


START_MAP_SETTINGS = ("reference_map",)        # settings that name a start map by its file
MAP_EXT = (".mrc", ".map", ".mrc.gz", ".map.gz", ".ccp4", ".mrcs")


def start_maps(spec, ins: dict, settings: dict | None = None) -> list:
    """What starts a job's map, as the user gave it: [("job", reference, class) | ("file", path, 0)] - the references
    of every map input named reference... (Refine3D / LocalRefine / Class3D `reference`, HeteroRefine `references`:
    one job, a list, or kept as a setting; the class from "job:class" or the setting <input>_class) and the files of
    START_MAP_SETTINGS. A file is never read as a job, whatever its name. The one list behind inherited_start_left:
    a job type with a new start-map input or setting is covered when it is named so, or listed there."""
    out = []
    st = settings or {}
    for i in spec.inputs:
        if i.kind != "map" or not (i.name.startswith("reference") or (spec.type, i.name) in START_MAP_INPUTS):
            continue
        try:
            k = int(st.get(f"{i.name}_class") or 0)
        except (TypeError, ValueError):
            k = 0
        for src in (ins, st):
            v = src.get(i.name)
            for r in (v if isinstance(v, (list, tuple)) else ref_list(v)):
                r = str(r).strip()
                if r.lower() in ("", "0", "none"):
                    continue
                job_ = re.fullmatch(r"\d+(_[^\s:/\\]*)?(:\d+)?", r) and not r.lower().endswith(MAP_EXT)
                out.append(("job", r, k) if job_ else ("file", r, 0))   # (a job number or folder name; a map file
                #                                                          stays a file, whatever its name)
    names = {f.name for f in dataclasses.fields(spec.settings)} if dataclasses.is_dataclass(spec.settings) else set()
    for k in START_MAP_SETTINGS:
        if k in names and str(st.get(k) or "").strip():
            out.append(("file", str(st[k]).strip(), 0))
    return out


def start_frames(project: Project, spec, ins: dict, settings: dict | None = None, q: Job | None = None,
                 classes=(), search_new: bool = False) -> list:
    """The frame id (mapframe) of every start map given, None for one whose frame is not known (a file from outside
    the project's job folders, a reference that names no job); of a reference job, every map it can start the job
    with (mapframe.reference_frames: the maps behind it; q, the poses job, with the classes its particles are in)."""
    from . import mapframe
    out = []
    q = q if spec.type in CLASS_BY_PARTICLES else None     # (other jobs read a class map not chosen by the particles)
    for kind, v, k in start_maps(spec, ins, settings):
        try:
            out += [mapframe.frame_of_file(project, v)] if kind == "file" else \
                mapframe.reference_frames(project, v, k, q, classes, search_new,
                                          whole=reads_whole(spec.type, settings or ins))
        except (KeyError, ValueError, TypeError):
            out.append(None)
    return out


def inherited_start_left(project: Project, spec, j: Job, q: Job, ins: dict, reg: dict | None = None,
                         settings: dict | None = None, classes=(), known_only: bool = False) -> bool:
    """Whether 3D poses q found UPSTREAM of the particles job j (poses_inherited: through a 2D classification, an
    extraction ...) are left out of a job's default: when a start map was given (start_maps: a reference job or
    jobs, a reference map file) that is not in the frame of those poses. Frames are compared by their recorded ids
    (mapframe: the map's own record, the poses job's), so a map made at those poses - a reconstruction, a sharpened
    or resampled map, the template they were matched with - keeps them, and a map turned into a symmetry frame,
    another ab initio model, or a file from outside the project (no known frame) does not: the job then starts from
    that map alone; the poses input given says otherwise. Poses j holds or names itself (a Select of a refinement)
    are never left out. An export (NO_INHERITED_POSES) never takes them unasked: a selection of 2D classes is
    exported as it was, with its 2D alignment. known_only: only a start map whose frame is known and another than the
    poses' known frame counts (poses the user named: a known mismatch is refused, an unknown one is the user's call)."""
    try:
        if not poses_inherited(project, j, reg):
            return False
    except (KeyError, ValueError):
        return False
    if spec.type in NO_INHERITED_POSES:
        return not known_only
    from . import mapframe
    st = settings or {}
    ks = tuple(classes) or tuple(sorted(poses_classes(project, j, q)))    # (a frame per class - several ab initio
    #                                              models, a search of every orientation per reference: the classes
    #                                              these particles are in, by uid; not traced: unknown)
    sn = _truthy(st.get("search_new", False))
    frames = start_frames(project, spec, ins, settings, q, ks, sn)
    if not frames and spec.type in IMPLIED_MAP:  # (no start map given: the poses job's own, as the job reads it)
        frames = mapframe.reference_frames(project, q.id, _int(st.get("reference_class")), q, ks, sn,
                                           whole=reads_whole(spec.type, st))
    if not frames:
        return False
    pf = mapframe.poses_frame(project, q, classes)
    if pf is None and not classes and ks:
        pf = mapframe.poses_frame(project, q, ks)
    if known_only:
        return pf is not None and any(f is not None and f != pf for f in frames)
    return any(not mapframe.same_frame(f, pf) for f in frames)


def named_poses_refusal(project: Project, spec, j: Job, q: Job, ins: dict, reg: dict | None = None,
                        settings: dict | None = None, classes=()) -> str:
    """Why poses q named by the user cannot start a job on particles j ("" when they can): q is found upstream of j
    (through a 2D classification ...) and a start map is in a known frame other than theirs - a map made elsewhere,
    turned or moved, never one they fit (a named poses input is otherwise taken as named)."""
    try:
        if not any(q_.id == q.id and path for q_, path in poses_candidates(project, j, reg)[0]):
            return ""
    except (KeyError, ValueError):
        return ""
    if not inherited_start_left(project, spec, j, q, ins, reg, settings, classes, known_only=True):
        return ""
    return (f"{spec.type}: the start map is in another frame than the 3D poses of {q.name} (found upstream of "
            f"{j.name}): choose a start map made at those poses, or leave the poses input empty to start from the "
            f"map alone")


def upstream_start(project: Project, spec, j: Job, q: Job, ins: dict, reg: dict | None = None,
                   settings: dict | None = None, classes=()) -> Job | None:
    """The poses found upstream of particles job j that this job starts from: q (poses_of) unless a start map in
    another frame leaves it out - then the next poses job upstream that can be the default (poses_ranked) and is in
    the frame of the start maps given, else None."""
    if not inherited_start_left(project, spec, j, q, ins, reg, settings, classes):
        return q
    if spec.type in NO_INHERITED_POSES:
        return None
    for q2, _ in poses_ranked(project, j, reg):
        if q2.id != q.id and not inherited_start_left(project, spec, j, q2, ins, reg, settings):
            return q2
    return None


def _int(v) -> int:
    try:
        return int(v or 0)
    except (TypeError, ValueError):
        return 0


def reads_whole(job_type: str, st: dict) -> bool:
    """Whether a job reads the whole particle's map behind its reference (mapframe.WHOLE_MAP_READERS; a LocalRefine
    only when it subtracts)."""
    from . import mapframe
    if job_type == "LocalRefine":
        return _truthy((st or {}).get("subtract", True))
    return job_type in mapframe.WHOLE_MAP_READERS


POSES_CARRIED = "poses_carried"   # a job's parameter: its poses input is the one an earlier job found for itself
# (jobs.poses_carried: an edit of other inputs, a graph copy) - checked at the run even when not upstream
POSES_NAMED = "poses_named"   # a job's parameter: its poses input was named by the user when it was made (jobs.
# _mark_named_poses; carried by a rerun, dropped when the queue points the poses at another job). Poses found upstream
# of the particles and not so named are checked again when the job runs (upstream_poses_refusal)


def upstream_poses_refusal(project: Project, job: Job, pj: Job, qj: Job, kept: int, total: int, classes=(),
                           expanded: bool = False) -> str:
    """Why a job cannot run at the 3D poses of qj found upstream of its particles pj ("" when it can; when the user
    named qj; when qj holds or names its own poses for pj): fewer than POSES_COVER_MIN of its particles have a pose
    there (kept of total, per particle; not with search_new, where the others search first - unless a class choice or
    symmetry copies keep them out), or a start map given is not in the frame of those poses (mapframe, from the records
    of the jobs that have run: the job may have been made on a prediction from their settings)."""
    p = getattr(job, "params", None) or {}
    from .jobinputs_core import POSES_COVER_MIN, poses_candidates
    if _truthy(p.get(POSES_NAMED, False)):
        spec_ = _reg().get(job.type)
        if spec_ is None:
            return ""
        pp_ = dict(p)
        if str(p.get("reference_map") or "").strip() and str(p.get("reference")).strip() == str(qj.id):
            pp_.pop("reference", None)
        return named_poses_refusal(project, spec_, pj, qj, pp_, None, pp_, classes)
    try:
        cands = poses_candidates(project, pj)[0]
        upstream = any(q_.id == qj.id and path for q_, path in cands)
        if not upstream and (not _truthy(p.get(POSES_CARRIED, False)) or any(q_.id == qj.id for q_, _ in cands)):
            return ""                            # (named, or the particles job's own)
    except (KeyError, ValueError):
        return ""
    again = (f"make the job again (without them it starts from the map alone), or name {qj.name} as its poses input "
             f"to use them as they are")
    joins = _truthy(p.get("search_new", False)) and not classes and not expanded
    if upstream and total and kept < POSES_COVER_MIN * total and not joins:
        return (f"{job.type}: {qj.name}, the 3D poses found upstream of {pj.name}, has poses for {kept:,} of its "
                f"{total:,} particles now that it has run (under {POSES_COVER_MIN:.0%}): " + again)
    spec = _reg().get(job.type)
    if spec is None:
        return ""
    from . import mapframe
    ks = tuple(classes) or tuple(sorted(poses_classes(project, pj, qj)))
    sn = _truthy(p.get("search_new", False))
    pp = dict(p)
    if str(p.get("reference_map") or "").strip() and str(p.get("reference")).strip() == str(qj.id):
        pp.pop("reference", None)                # (the maker stored the poses job; the file replaces its map)
    frames = start_frames(project, spec, pp, pp, qj, ks, sn)
    if not frames and spec.type in IMPLIED_MAP:
        frames = mapframe.reference_frames(project, qj.id, _int(p.get("reference_class")), qj, ks, sn,
                                           whole=reads_whole(spec.type, p))
    if not frames:                               # (no start map: a Reconstruct)
        return ""
    pf = mapframe.poses_frame(project, qj, classes)
    if pf is None and not classes and ks:
        pf = mapframe.poses_frame(project, qj, ks)
    if any(not mapframe.same_frame(f, pf) for f in frames):
        return (f"{job.type}: the start map is not in the frame of the 3D poses of {qj.name}, found upstream of "
                f"{pj.name} (known now that the jobs before this one have run: a map turned or moved into a symmetry "
                f"frame, another class's map ...): " + (again if pf is None or None in frames else
                                                        "make the job again (without them it starts from the map "
                                                        "alone), or choose a start map made at those poses"))
    return ""


def same_frame(project: Project, r: Job, q: Job, r_class: int = 0, q_classes=()) -> bool:
    """Whether map job r's map (class r_class) is in the frame of poses job q's poses: their recorded frame ids
    (mapframe) are the same."""
    from . import mapframe
    return mapframe.same_frame(mapframe.frame(project, r, r_class), mapframe.poses_frame(project, q, q_classes))


from .jobrules import CLASS_HELIX_TYPES, HELICAL_CLASS_SOURCES  # noqa: E402  (the rule book)


def class_helix(project, job_type: str, ref) -> dict:
    """The helical settings a job of job_type made on one class ("job:class") of a HeteroRefine with helical classes
    continues with: the class's refined rise / twist, point group and diameter (helparams.class_settings); {} for any
    other job, type or reference (a class out of range: the input check refuses it)."""
    if isinstance(ref, (list, tuple)):
        ref = ref[0] if len(ref) == 1 else None
    if job_type not in CLASS_HELIX_TYPES or ref in (None, "", 0) or "," in str(ref):
        return {}
    try:
        jr, k = parse_ref(ref)
        j = project.job(jr)
    except (KeyError, ValueError, TypeError):
        return {}
    if j.type not in HELICAL_CLASS_SOURCES or not k:
        return {}
    from .helparams import class_settings
    try:
        return class_settings(project.summary_of(j), j.params, int(k))
    except ValueError:
        return {}


def _class_screw(project, spec, inputs: dict, ins: dict, given: dict, st: dict, fields, helix) -> None:
    """A Refine3D on one class of a HeteroRefine with helical classes (the poses job and one class, however the class
    was given: "job:class" as particles or poses, the job with one class listed, or a selection holding one class's
    particles): the class's own screw in the settings left at their defaults when no rise is given (class_helix) - a
    helical class refined without it is refined wrongly. A helix job named with another screw is refused, not taken
    (the form preselects the newest one)."""
    from .helparams import rise_given
    poses_in = next((x for x in spec.inputs if x.kind == "poses"), None)
    pq = ins.get(poses_in.name) if poses_in is not None else None
    if pq in (None, "", 0, "0", "none"):
        return
    try:
        jr, k = parse_ref(pq)
    except (ValueError, TypeError):
        return
    try:
        pj = project.job(jr)
    except (KeyError, ValueError):
        return
    if pj.type not in HELICAL_CLASS_SOURCES or spec.type not in CLASS_HELIX_TYPES:
        return
    cls = sorted(set(_class_list(st.get("classes")) if "classes" in fields else []))
    if not k and len(cls) == 1:
        k = cls[0]
    pin = next((x for x in spec.inputs if x.kind == "particles"), None)
    if not k and not cls and pin is not None:          # a selection of its particles: the classes they are in
        try:
            src = project.job(parse_ref((inputs or {}).get(pin.name))[0])
        except (KeyError, ValueError, TypeError):
            src = None
        if src is not None and src.id != pj.id:
            from .jobinputs_core import poses_classes
            in_cls = poses_classes(project, src, pj)
            k = in_cls[0] if len(in_cls) == 1 else 0
    hx = class_helix(project, spec.type, f"{jr}:{k}") if k else {}
    if not hx:
        return
    if helix not in (None, "", 0, "0", "none"):
        from .helindexjob import fill_settings, helix_text
        hid, held = fill_settings(project, spec, helix, {})
        r, t, sy = held["helical_rise_a"], held["helical_twist_deg"], str(held["helical_sym"]).upper()
        if abs(r - hx["helical_rise_a"]) > 5e-4 * r + 1e-6 or abs(abs(t) - abs(hx["helical_twist_deg"])) > 5e-3 \
                or sy != hx["helical_sym"]:
            own = dict(rise_a=hx["helical_rise_a"], twist_deg=hx["helical_twist_deg"], sym=hx["helical_sym"])
            raise ValueError(f"{spec.type}: the particles are class {k} of {project.job(jr).name}, refined with its own "
                             f"helical symmetry ({helix_text(own)}), but the helix input names job {hid:03d} "
                             f"({helix_text(dict(rise_a=r, twist_deg=t, sym=sy))}). Clear the helix input to refine "
                             f"with the class's symmetry, or type the values to refine with")
    if rise_given(given):                           # (a matching helix job: the class's hand and diameter still go on)
        return
    for f, v in hx.items():
        if f in fields and str(given.get(f) if given.get(f) is not None else "").strip().upper() in ("", "0", "0.0", "C1"):
            given[f] = st[f] = v


def apply(project: Project, spec, inputs: dict, settings: dict, reg: dict | None = None) -> tuple[dict, dict]:
    """A job's inputs as the user gave them (particles = any job with particles or poses, "job:class" references,
    lists for many inputs) -> (inputs, settings) as make() takes them: particles = the images job and poses = the
    alignment job (unless poses was given), class references as the settings classes / cls / reference_class, many
    inputs stored as settings lists. Raises ValueError for references the job cannot take."""
    from .jobspec import input_classes
    reg = reg or _reg()
    fields = _fields(spec)
    ins, st = dict(inputs or {}), dict(settings or {})
    names = {i.name: i for i in spec.inputs}
    poses_in = next((i for i in spec.inputs if i.kind == "poses"), None)
    ref_in = names.get("reference")

    given = dict(st)                                # the settings as the user gave them (a class typed in the form)
    put = {}                                        # field -> (class, what) written from a "job:class" reference

    def put_class(i, k, what, j=None):
        if not input_classes(spec, i):
            if i.kind in ("particles", "poses"):
                raise ValueError(f"{spec.type} takes all particles of a job, not one class ({what}): make a Select "
                                 f"job of that class first (the classification's gallery)")
            raise ValueError(f"{spec.type}: {i.name} takes a whole job, not one class ({what}): choose the job itself")
        if j is not None:
            check_class_range(project, spec, i.name, [k], j)
        for f in class_fields_of(i):
            if f in fields:                         # the reference names the class: the setting follows it
                want = [k] if f == "classes" else k
                if f in put and put[f][0] != k:     # two inputs naming different classes for one setting
                    raise ValueError(f"{spec.type}: {put[f][1]} and {what} were both chosen, but the job takes one "
                                     f"class ({_label(spec, f)}): choose one of them")
                had = _class_list(given.get(f))
                if had and had != [k] and f not in put:   # a class typed in the form that the input contradicts
                    raise ValueError(f"{spec.type}: {i.name} is {what}, but {_label(spec, f)} says "
                                     f"{', '.join(map(str, had))}. To take several classes, choose the whole "
                                     f"{j.name if j is not None else 'job'} and list them in {_label(spec, f)}; "
                                     f"else leave {_label(spec, f)} empty")
                put[f] = (k, what)
                st[f] = want
                return f
        return None

    no_poses = poses_in is not None and str(ins.get(poses_in.name, "")).strip().lower() == "none"
    if no_poses:                                    # explicitly none: not the particles job's poses either
        ins[poses_in.name] = None

    def tomo_poses(j):
        """The tomo job whose poses tilt-stack particles carry, for a poses input that takes it, else None."""
        if poses_in is None or no_poses or not set(poses_in.types) & set(TOMO_3D[1:]):
            return None
        from .tomo_class2d import tomo_behind
        tb = tomo_behind(project, j)
        if tb is None:
            return None
        if tb[0].type not in poses_in.types:
            raise ValueError(f"{spec.type} keeps the particles' poses fixed: {tb[0].name} holds tilt stacks without 3D "
                             f"poses - refine them first (TomoRefine3D or TomoReconstructParticle) and choose that job")
        return tb[0]
    for i in spec.inputs:
        v = ins.get(i.name)
        if i.many:
            supplied = i.name in ins
            refs = [_many_ref(project, spec, i, r) for r in ref_list(v if supplied else st.get(i.name))]
            refs = [r for r in refs if r is not None]
            if i.setting:
                ins.pop(i.name, None)
                if supplied or i.name in st:
                    st[i.name] = refs
            else:
                ins[i.name] = refs
            continue
        if i.setting and i.kind == "helix":         # a chosen helical symmetry: fills the helical settings left
            hv = v if v not in (None, "", 0, "0", "none") else st.get(i.name)     # at their defaults (helindexjob)
            _class_screw(project, spec, inputs, ins, given, st, fields, hv)      # (one class of a helical HeteroRefine first)
            ins.pop(i.name, None)
            if hv in (None, "", 0, "0", "none"):
                if i.name in st:
                    st[i.name] = 0
                continue
            from .helindexjob import fill_settings
            hid, filled = fill_settings(project, spec, hv, given)
            st.update({k: v2 for k, v2 in filled.items() if k in fields})
            st[i.name] = hid
            continue
        if i.setting:
            if v not in (None, "", 0, "0", "none"):
                st[i.name] = v
            ins.pop(i.name, None)
            continue
        if v in (None, "", 0, "0", "none"):
            ins.pop(i.name, None)
            continue
        zero_class(spec, i, v)
        v = subset_ref(project, v)                  # subset k of a split ParticleSets job: that subset's own job
        jr, k = parse_ref(v)
        j = project.job(jr)
        why = input_refusal(project, spec, i, j, reg)   # the chooser's rule too (candidates)
        if why:
            raise ValueError(why)
        if k and not has_classes(j):
            raise ValueError(f"{j.name} has no classes (asked for class {k})")
        if j.type in SET_JOBS and i.name == "micrographs" and spec.type not in ("Starred", "BestMicrographs"):
            if not j.params.get("micrographs"):          # stored as ever: the micrographs job + the curate setting (a
                raise ValueError(f"{j.name} holds no micrographs yet")   # Starred job's set is asked as a Curate's)
            gc = str(given.get("curate") or "").strip().lower()
            if gc not in ("", "0", "none", "null") and project.job(int(gc) if gc.isdigit() else gc).id != j.id:
                raise ValueError(f"{spec.type}: micrographs = {j.name} (its own set of micrographs), but curate names "
                                 f"{project.job(int(gc) if gc.isdigit() else gc).name}: choose one of them")
            ins[i.name], st["curate"] = j.params["micrographs"], j.id
            continue
        if i.kind == "particles" and "poses" not in i.require and holds(project, j, reg) & {"images", "poses"}:
            r = resolve_particles(project, v, reg)
            ins[i.name] = r["images"].id
            if POSES_FROM in fields and poses_in is None:
                st[POSES_FROM] = pose_source(project, j, r["images"], st.get(POSES_FROM), reg)
            q = r["poses"] or tomo_poses(j)
            if q is not None and r["poses"] is not None and q.id != j.id:   # found upstream: not with a start map
                q = upstream_start(project, spec, j, q, ins, reg, st,       # in another frame (of the classes
                                   _class_list(st.get("classes")) if "classes" in fields else ())   # taken)
            named_ = ins.get(poses_in.name) if poses_in is not None else None
            if named_ not in (None, "", 0, "0", "none") and r["poses"] is not None:   # (q: None when left out)
                try:
                    qn_ = project.job(parse_ref(named_)[0])
                except (KeyError, ValueError):
                    qn_ = None
                why_ = qn_ is not None and named_poses_refusal(
                    project, spec, j, qn_, ins, reg, st, _class_list(st.get("classes")) if "classes" in fields else ())
                if why_:
                    raise ValueError(why_)
            if poses_in is not None and ins.get(poses_in.name) in (None, "", 0) and q is not None and not no_poses:
                if q.type in poses_in.types:
                    ins[poses_in.name] = q.id
                elif q.id == j.id:                   # the alignment job chosen: its poses must be usable here
                    raise ValueError(f"{spec.type} cannot take the poses of {j.name}: "
                                     + (refused(spec.type, q) or f"{q.type} poses are not used by {spec.type}"))
            if k:
                if no_poses and "classes" in fields and poses_in is not None:
                    # without poses every particle of the images job is refined: the class would only pick a map
                    raise ValueError(f"{spec.type}: particles = class {k} of {j.name} with poses \"none\": without "
                                     f"poses the class's particles cannot be told apart, every particle of "
                                     f"{r['images'].name} would be used. Keep the class's poses (poses: from the "
                                     f"particles job), or make a Select job of that class first")
                put_class(i, k, f"class {k} of {j.name}", j)
                # the class chosen is j's: its poses go with it. A poses job given too (the form prefills the newest
                # alignment) without classes would leave the class to look for in a job that has none (Modes3D with
                # particles = class 4 of a Class3D and poses from a Refine3D -> "<Refine3D> has no 3D
                # classes"): the class's job is the poses (the form shows "from the particles job" once a class card
                # is chosen). Another job with classes of its own as the poses would read class k of THAT job, not
                # the class shown: refused
                pq = ins.get(poses_in.name) if poses_in is not None else None
                if poses_in is not None and q is not None and q.id == j.id and not no_poses \
                        and pq not in (None, "", 0) and project.job(parse_ref(pq)[0]).id != j.id:
                    pj_ = project.job(parse_ref(pq)[0])
                    if has_classes(pj_):
                        raise ValueError(f"{spec.type}: particles = class {k} of {j.name}, but the poses are "
                                         f"{pj_.name}, a job with classes of its own: class {k} would be read in "
                                         f"{pj_.name}. Choose poses \"from the particles job\" (the class's poses), "
                                         f"or the whole {pj_.name} as the particles with the classes listed")
                    if j.type in poses_in.types:
                        ins[poses_in.name] = j.id
                if ref_in is not None and ins.get("reference") in (None, "", 0) and "reference_class" in fields \
                        and st.get("reference_class") in (None, "", 0) and poses_in is not None \
                        and ins.get(poses_in.name) == j.id:
                    st["reference_class"] = k            # the class's own map starts it
        else:
            ins[i.name] = j.id
            q = tomo_poses(j) if i.kind == "particles" else None
            if q is not None and ins.get(poses_in.name) in (None, "", 0):
                ins[poses_in.name] = q.id
            if k:
                put_class(i, k, f"class {k} of {j.name}", j)
    for k in ("curate", "templates", "select", "recenter"):
        if k in st and str(st[k]).strip().lower() in ("", "0", "none", "null"):
            st[k] = 0                     # the form sends the setting as text, "0": no job (was 'no job 0')
    # HeteroRefine keeps the classes apart, but only its first-iteration global search gives a particle a pose in
    # another model's frame: without it every particle keeps its own model's pose for every reference (beta-gal
    # InitialModel, two models of 3,187 / 781: global search off moved 11 particles between classes, on 437, class 1
    # 6.53 -> 6.13 A) - the classes stay the ab initio models, frozen by the frame mismatch
    hetero_local = spec.type == "HeteroRefine" and not _truthy(st.get("global_search", True))
    # poses of classes in frames of their own (several independently built InitialModel models, HeteroRefine classes
    # searched against references in different frames): no one map, refinement, classification or variability fits
    # them together (a Reconstruct of both models of a beta-gal InitialModel at their poses). A job keeping its
    # classes apart takes them, except a HeteroRefine without global search: it scores every particle against every
    # reference at its one pose, and a particle of one class has no pose for the others' maps
    q = project.job(parse_ref(ins[poses_in.name])[0]) \
        if poses_in is not None and ins.get(poses_in.name) not in (None, "", 0) else None
    M, im = separate_frames(project, q) if q is not None else (0, None)
    if M and (spec.type not in KEEPS_CLASSES or hetero_local):
        pin = next((x for x in spec.inputs if x.kind == "particles"), None)
        imj = project.job(ins[pin.name]) if pin is not None and ins.get(pin.name) not in (None, "", 0) else None
        cls_ = _class_list(st.get("classes")) if "classes" in fields else []
        used = pooled_models(project, imj, im if q.type == "Subtract" else q, cls_)
        local_mixed = hetero_local and local_frames_differ(project, im, used, st.get("references") or
                                                           ins.get("references"))
        if local_mixed and im.type != "InitialModel":   # (every reference scored at each particle's one pose)
            raise ValueError(f"HeteroRefine with global_search off keeps each particle's pose for every reference, "
                             f"but the classes of {im.name} are each in a frame of their own: a particle of one class "
                             f"has no pose for the maps of the others. Turn global_search on, or refine each class alone "
                             f"(a Select of its class)")
        if local_mixed:
            raise ValueError(f"HeteroRefine with global_search off keeps each particle's pose for every reference, "
                             f"but the models of {im.name} were built independently, each in its own frame and "
                             f"hand: a particle of one model has no pose for the others, so the classes cannot "
                             f"exchange particles. Turn global_search on (the default: every class searches all "
                             f"orientations first), or make the models with seeds \"consensus\", or refine each "
                             f"model alone (a Select of its class)")
        if pooled_frames(project, im, used):
            raise ValueError(f"{spec.type} cannot take the poses of {q.name}: " + frames_text(im, used))
    # poses of an InitialModel that drew max_particles of its input at random: every particle of the input is refined
    # (the rest search all orientations first), unless the settings say otherwise (CB1 end to end: a Refine3D from the
    # InitialModel refined 99,916 of 915,394 selected particles, records/benchmarks/cb1-end-to-end.md)
    pin_ = next((x for x in spec.inputs if x.kind == "particles" and not x.many and not x.setting), None)
    if "search_new" in fields and "search_new" not in given and poses_in is not None and pin_ is not None \
            and ins.get(poses_in.name) not in (None, "", 0) and ins.get(pin_.name) not in (None, "", 0) \
            and not _class_list(st.get("classes")) and _truthy(st.get("global_search", True)):
        qr, qk = parse_ref(ins[poses_in.name])
        dj = None if qk else drawn_from(project, project.job(qr), reg)
        if dj is not None and project.job(ins[pin_.name]).id == dj.id:    # the whole input it drew from (make_drawn)
            st["search_new"] = True
        elif dj is None and not qk and not _helical_hetero(spec, st) \
                and _pending_model_input(project, project.job(qr), project.job(ins[pin_.name]), reg):
            st["search_new"] = True                 # (its input's set is read when the model has run:
            #                                         jobinputs.model_input_scope limits the newcomers to it)
    if st.get("curate") and ins.get("micrographs") not in (None, "", 0):
        cj = project.job(st["curate"])
        if cj.type not in SET_JOBS:                 # (a Pick of the same micrographs passed, and failed at run)
            raise ValueError(f"{spec.type}: curate must be a {'/'.join(SET_JOBS)} job, not {cj.name}")
        if int(cj.params.get("micrographs") or 0) != project.job(ins["micrographs"]).id:
            raise ValueError(f"{cj.name} curated other micrographs than {project.job(ins['micrographs']).name}")
    return ins, st


# ------------------------------------------------------------------------------------------------ what was asked
# A job is refused when it is made, with what to choose instead, rather than queued to fail at run time or to run on
# something else than its form showed: class numbers of the job they refer to (in range, of a job that has classes),
# settings naming a job (masks, templates, a curation) that holds what they need, and a job input given together with
# a file that would replace it at run time. new_job runs check_made after jobinputs.apply, before make().
CLASS_FIELDS = ("classes", "cls", "reference_class", "map_class", "compare_class", "template_class",
                "template_classes")
# a job input and a setting that replaces it at run time (both given: one would be silently ignored)
EXCLUSIVE = (("map", "map_path"), ("reference", "reference_path"), ("reference", "reference_map"),
             ("template", "template_file"), ("templates", "template_file"), ("path", "emdb_id"),
             ("grid", "particles"), ("positives", "network"), ("start", "start_file"))
_MASK_WORDS = ("auto", "dynamic", "static", "none", "sphere", "off", "refine", "halves", "input", "")


def _label(spec, f: str) -> str:
    """A setting's label as the form shows it ("Use only classes"), with its name."""
    try:
        from .uimeta import TYPES
        lab = (TYPES.get(spec.type, {}).get("fields", {}).get(f) or {}).get("label")
    except Exception:                               # noqa: BLE001 - a label is a nicety
        lab = None
    return f"\"{lab}\" ({f})" if lab else f


def class_count(project: Project, job: Job) -> int | None:
    """How many 3D classes a job with classes has (None: not known yet, or not a job with classes): a finished job's
    class table, else what its settings ask (Class3D n_classes, HeteroRefine references, InitialModel n_models, ...)."""
    if not has_classes(job):
        return None
    if job.status == "finished":
        s = project.summary_of(job)
        ns = [int(c.get("cls") or 0) for c in class_table(s)]
        if isinstance(s.get("classes"), int):
            ns.append(int(s["classes"]))
        if ns and max(ns) > 0:
            return max(ns)
    p = job.params or {}
    if job.type == "Class3D":
        return int(p.get("n_classes") or 0) or None
    if job.type == "HeteroRefine":
        return len(ref_list(p.get("references"))) or None
    if job.type == "InitialModel":
        return int(p.get("n_models") or 0) or None
    if job.type == "ModeMaps" and str(p.get("kind") or "clusters") in ("clusters", "bins"):
        return int(p.get("n_clusters" if str(p.get("kind") or "clusters") == "clusters" else "n_bins") or 0) or None
    return None


def classes_2d(project: Project, job: Job) -> tuple[int | None, list | None]:
    """A 2D classification's class count (None: not known yet) and, for a Select of one, the classes it kept (else
    None): the numbers a 2D class setting (InitialModel / ClassAverages classes, Pick template_classes) takes."""
    if job.type == "Select":
        src = project.job(job.params["source"]) if job.params.get("source") not in (None, "", 0) else None
        n = classes_2d(project, src)[0] if src is not None and src.type == "Class2D" else None
        own = [int(k) for k in job.params.get("classes") or []]
        return n, (own if job.status == "finished" or own else None)
    s = project.summary_of(job) if job.status == "finished" else {}
    n = s.get("classes") if isinstance(s.get("classes"), int) else None
    if n is None and job.type == "Class2D":
        n = int((job.params or {}).get("n_classes") or 0) or None
    return n, None


def check_class_range(project: Project, spec, what: str, ks, j: Job, n: int | None = None, two_d: bool = False):
    """Refuse class numbers a job does not have: below 1, above its class count, or any class of a job without
    classes. what: the setting or input asking (its label in the message)."""
    ks = _class_list(ks)
    if not ks:
        return
    name = _label(spec, what) if what in CLASS_FIELDS else what
    if not two_d and not has_classes(j):
        raise ValueError(f"{spec.type}: {name} asks for class {', '.join(map(str, ks))}, but {j.name} has no "
                         f"classes. Leave it empty, or choose a 3D classification (or one of its classes) instead")
    if n is None and not two_d:
        n = class_count(project, j)
    bad = [k for k in ks if k < 1 or (n is not None and k > n)]
    if bad:
        have = f"classes 1 - {n}" if n else "classes numbered from 1"
        raise ValueError(f"{spec.type}: {name} asks for class {', '.join(map(str, bad))}, but {j.name} has {have}. "
                         f"Choose one of them")


def _ref_job(project: Project, v):
    if v in (None, "", 0, "0", "none") or isinstance(v, (list, tuple)):
        return None
    try:
        return project.job(parse_ref(v)[0])
    except (KeyError, ValueError):
        return None


def _setting_job(project: Project, v):
    """The job a setting names (a number, "012_name"), or None for a keyword / path / nothing."""
    t = str(v if v is not None else "").strip()
    if not t or t in ("0", "null") or t.lower() in _MASK_WORDS or t.endswith((".mrc", ".map", ".mrcs", ".gz")) or "/" in t or "\\" in t:
        return None
    if not (t.isdigit() or re.fullmatch(r"\d{3}_\w+", t)):
        return None
    try:
        return project.job(int(t) if t.isdigit() else t)
    except (KeyError, ValueError):
        raise ValueError(f"there is no job {t!r} in this project") from None


def check_exclusive(spec, s, given: dict) -> None:
    """Refuse two alternatives when the job would use only one, including a queued Structor job's stored start input."""
    names = {i.name for i in spec.inputs}
    fields = {f.name for f in dataclasses.fields(spec.settings)}

    def present(k):
        if k in names:
            return given.get(k) not in (None, "", 0, "0", "none", [])
        v = getattr(s, k) if k in fields else None
        if k == "start_file" and isinstance(v, str):
            return bool(v.strip())
        return v not in (None, "", 0, "0", "none", (), [])

    for a, b in EXCLUSIVE:
        if present(a) and present(b):
            if (a, b) == ("start", "start_file"):
                raise ValueError(f"{spec.type}: Choose Start model (start) or Start model file (start_file), not both.")
            la = f"the {a} input" if a in names else _label(spec, a)
            lb = f"the {b} input" if b in names else _label(spec, b)
            raise ValueError(f"{spec.type}: both {la} and {lb} were given; the job would use only one of them. Give "
                             f"one, clear the other")


def check_made(project: Project, spec, inputs: dict, s, given: dict | None = None, reg: dict | None = None) -> tuple:
    """What a job is made with, checked before make() (module comment above). A class setting that names nothing in
    the input chosen (a class of a job without classes: a value left from an earlier choice or copied from another
    job) is dropped - set to its empty value on s, so the stored settings show what runs; what would fail at run time
    or run on something else than was asked (a class the job does not have, two choices that contradict each other, a
    setting naming a job that holds nothing it needs, a job input and a file that would replace it) is refused with
    what to choose instead. inputs: as apply returned them; s: the settings object; given: the inputs as the user
    gave them. Returns (the settings with what was dropped emptied, notes on what was dropped)."""
    reg = reg or _reg()
    fields = {f.name for f in dataclasses.fields(spec.settings)}
    names = {i.name: i for i in spec.inputs}
    given = dict(given or {})
    notes = []
    val = lambda f: getattr(s, f, None)              # noqa: E731

    def drop(f, why):
        nonlocal s
        old = val(f)
        s = dataclasses.replace(s, **{f: type(old)() if isinstance(old, (list, tuple)) else 0})
        notes.append(f"{_label(spec, f)} {', '.join(map(str, _class_list(old)))} dropped: {why}")

    check_exclusive(spec, s, given)

    poses_in = next((i for i in spec.inputs if i.kind == "poses"), None)
    if spec.type == "ExportParticles":              # tomography particles: RELION 5 files of the job as it is - the
        from .exportjob import TOMO, tomo_refusal    # make's refusal, here so a check (api / MCP) says it too
        pj_ = _ref_job(project, inputs.get("particles"))
        if pj_ is not None and pj_.type in TOMO:
            why = tomo_refusal(pj_, s, _ref_job(project, inputs.get("poses")) is not None)
            if why:
                raise ValueError(why)

    def poses_job():
        if poses_in is not None and inputs.get(poses_in.name) not in (None, "", 0, "none"):
            return _ref_job(project, inputs[poses_in.name])
        pj = _ref_job(project, inputs.get("particles"))
        if pj is None:
            st = _ref_job(project, inputs.get("stacks"))  # the tomography jobs: tilt stacks with their poses
            return st if st is not None and st.type == "TomoClass3D" else None
        from .reconstruct import default_poses         # (an Extract of template-matched picks: their poses)
        q = default_poses(project, pj)
        # poses found upstream that apply left out (an export, another start map) are not found again here: a classes
        # setting then names the particles' own classes, as it did (an export of 2D classes [2] kept every particle)
        if q is not None and q.id != pj.id:
            q = upstream_start(project, spec, pj, q, inputs, reg,
                               dataclasses.asdict(s) if dataclasses.is_dataclass(s) else {})
        return q

    if spec.type == "InitialModel":                 # start and input together (classes need 2D classes): what make
        c_ = _ref_job(project, inputs.get("class2d"))   # refuses, refused here too, so a check says it (api / MCP)
        if c_ is not None:
            from .jobs_initial import check_start
            ks_ = _class_list(val("classes"))
            pending_class(c_, ks_)
            if "classes" in fields and ks_:         # (stored as numbers: "2.0" read as 2 when the job runs)
                s = dataclasses.replace(s, classes=tuple(ks_))
            check_start(project, c_, s)

    # -- classes: of the poses job (2D classes of a 2D classification for InitialModel / ClassAverages / Export)
    ks = _class_list(val("classes")) if "classes" in fields else []
    if ks:
        if spec.type == "InitialModel":
            c = _ref_job(project, inputs.get("class2d"))
            if c is not None and c.type == "Select":
                own = sorted(int(k) for k in c.params.get("classes") or [])
                if own and sorted(ks) != own:
                    raise ValueError(f"InitialModel: {_label(spec, 'classes')} says {', '.join(map(str, ks))}, but "
                                     f"{c.name} is a selection of classes {', '.join(map(str, own))}: its classes are "
                                     f"used. Leave it empty, or choose the Class2D job itself with the classes listed")
                drop("classes", f"{c.name}'s own classes are used")
            elif c is not None and c.type != "Class2D" and has_classes(c):   # 3D classes: those classes' particles
                check_class_range(project, spec, "classes", ks, c)
            elif c is not None and c.type != "Class2D":
                drop("classes", f"{c.name} is not a 2D classification: all its particles are used")
            elif c is not None:
                check_class_range(project, spec, "classes", ks, c, classes_2d(project, c)[0], two_d=True)
        elif spec.type == "ClassAverages":
            c = _ref_job(project, inputs.get("class2d"))
            if c is not None:
                src = c if c.type == "Class2D" else (_ref_job(project, c.params.get("source")) if c.type == "Select"
                                                     else None)
                if src is not None and src.type == "Class2D":
                    check_class_range(project, spec, "classes", ks, src, classes_2d(project, src)[0], two_d=True)
                else:
                    q = poses_of(project, c, reg)
                    if q is not None and has_classes(q):
                        check_class_range(project, spec, "classes", ks, q)
                    elif q is not None:
                        drop("classes", f"{q.name} has no classes: every particle is used")
        else:
            q = poses_job()
            pj = _ref_job(project, inputs.get("particles"))
            if spec.type == "ExportParticles" and pj is not None:
                from .exportjob import TOMO, tomo_refusal
                if pj.type in TOMO:                 # (refused, never dropped: the export takes every particle)
                    raise ValueError(tomo_refusal(pj, s, False) or "A tomography export exports every particle of "
                                     f"{pj.name}: clear the classes.")
            src = None
            if q is None and pj is not None and pj.type in ("Class2D", "Select"):   # ExportParticles: 2D classes
                src = pj if pj.type == "Class2D" else _ref_job(project, pj.params.get("source"))
            if src is not None and src.type == "Class2D":
                check_class_range(project, spec, "classes", ks, src, classes_2d(project, src)[0], two_d=True)
            elif q is None or not has_classes(q):
                drop("classes", f"{q.name} has no classes: every particle is used" if q is not None else
                     "these particles come with no poses of a classification: every particle is used")
            else:
                check_class_range(project, spec, "classes", ks, q)

    # -- one class of a map / refinement input (cls, reference_class, <input>_class)
    def one(f, j):
        k = int(val(f) or 0)
        if not k:
            return
        if j is None:
            return drop(f, "no job is chosen for it to be a class of")
        if not has_classes(j) and j.type in ("Select", "CtfRefine", "Polish", "ParticleSets"):
            rb = refinement_behind(project, j, reg)
            if rb is not None and has_classes(rb[0]):
                if rb[1] and rb[1] != k:
                    raise ValueError(f"{spec.type}: the particles of {j.name} are class {rb[1]} of {rb[0].name}, but "
                                     f"{_label(spec, f)} says {k}. Leave it at {rb[1]} (or 0)")
                return check_class_range(project, spec, f, [k], rb[0])
        if not has_classes(j):
            return drop(f, f"{j.name} has no classes (one map)")
        check_class_range(project, spec, f, [k], j)
    if "cls" in fields:
        main = next((i.name for i in spec.inputs if i.name in ("refine", "map", "maps") and not i.many), None)
        if main is not None:
            if "map_path" in fields and val("map_path") and int(val("cls") or 0):
                drop("cls", "the map is a file (no classes)")
            one("cls", _ref_job(project, inputs.get(main)))
    if "reference_class" in fields and int(val("reference_class") or 0):
        if "reference_map" in fields and val("reference_map"):
            drop("reference_class", f"the reference is the file {val('reference_map')} (no classes)")
        else:
            r = inputs.get("reference")
            one("reference_class", _ref_job(project, r) if r not in (None, "", 0) else poses_job())
    for i in spec.inputs:
        f = f"{i.name}_class"
        if f in fields and not i.many and i.name != "reference":     # (reference_class: above)
            if f"{i.name}_file" in fields and val(f"{i.name}_file") and int(val(f) or 0):
                drop(f, "the template is a file (no classes)")
            one(f, _ref_job(project, inputs.get(i.name)))

    # -- Pick: the templates job and its classes
    tj = _setting_job(project, val("templates")) if "template_classes" in fields else None   # (ManualPick: a count)
    if tj is not None and tj.type not in TEMPLATE_CLASS_JOBS \
            and not {"map", "templates"} & set(holds(project, tj, reg)):
        raise ValueError(f"{spec.type}: templates must be 2D class averages (Class2D, a Select of its classes, "
                         f"ClassAverages), projections (Generate projections) or a job holding a map, not {tj.name}")
    if tj is not None and tj.type == "Select":       # (the runner reads any Select's selected_classes.mrcs: a Select
        try:                                         # of 3D classes or of particles has none - refused when it ran)
            src = project.job(tj.params.get("source")) if tj.params.get("source") not in (None, "") else None
        except KeyError:
            src = None
        if src is None or src.type not in ("Class2D", "ClassAverages") or tj.params.get("mapscore"):
            raise ValueError(f"{spec.type}: templates from a Select must be a Select of 2D class averages; "
                             f"{tj.name} selects {'from ' + src.name if src is not None else 'particles'} - choose "
                             "the 3D job itself (its map is projected) or a Select of 2D classes")
    if tj is not None and "templates" in type_holds(tj.type) and (tj.params or {}).get("ctf"):
        raise ValueError(f"{spec.type}: {tj.name}'s projections carry a CTF; Pick correlates templates with "
                         "phase-flipped micrographs and needs them without (Generate projections with ctf off)")
    tk = _class_list(val("template_classes")) if "template_classes" in fields else []
    if tk:
        if tj is None and not ("template_file" in fields and val("template_file")):
            drop("template_classes", "no templates are chosen")
        elif tj is not None and tj.type in TEMPLATE_CLASS_JOBS:
            n, own = classes_2d(project, tj)
            if tj.type == "Select" and own is not None:
                miss = [k for k in tk if k not in own]
                if miss:
                    raise ValueError(f"{spec.type}: {_label(spec, 'template_classes')} asks for class "
                                     f"{', '.join(map(str, miss))}, but {tj.name} kept classes "
                                     f"{', '.join(map(str, own))}. Choose among those")
            check_class_range(project, spec, "template_classes", tk, tj, n, two_d=True)
        elif tj is not None and "templates" in holds(project, tj, reg):     # Generate projections: their numbers
            n = (project.summary_of(tj) or {}).get("projections") if tj.status == "finished" else None
            bad = [k for k in tk if k < 1 or (n and k > int(n))]
            if bad:
                raise ValueError(f"{spec.type}: {_label(spec, 'template_classes')} asks for projection "
                                 f"{', '.join(map(str, bad))}, but {tj.name} has projections 1 - {n or '?'}")
        elif tj is not None and not has_classes(tj):
            drop("template_classes", f"{tj.name} has one map (no classes)")
        elif tj is not None:
            if len(tk) > 1:
                raise ValueError(f"{spec.type}: templates from a map take one class of it ({tj.name}); "
                                 f"{_label(spec, 'template_classes')} lists {', '.join(map(str, tk))}")
            check_class_range(project, spec, "template_classes", tk, tj)
        elif any(k < 1 for k in tk):
            raise ValueError(f"{spec.type}: {_label(spec, 'template_classes')}: classes are numbered from 1")

    # -- a mask setting naming a job: it must hold a mask
    if "mask" in fields:
        mj = _setting_job(project, val("mask"))
        if mj is not None and mj.status == "deleted":
            raise ValueError(f"{spec.type}: {_label(spec, 'mask')} names {mj.name}, which is in the Trash. Restore it, "
                             f"or choose another MaskCreate job, a .mrc file, or a keyword")
        if mj is not None and "mask" not in holds(project, mj, reg):
            raise ValueError(f"{spec.type}: {_label(spec, 'mask')} names {mj.name}, which holds no mask. Choose a "
                             f"MaskCreate job (or a job that wrote the mask it used), a .mrc file, or a keyword")

    # -- an alignment of some classes given to a job that takes the images without poses (Class2D, MapScore ...)
    pi = names.get("particles")
    if pi is not None and pi.kind == "particles" and poses_in is None and not pi.many \
            and not ({"classes", "cls"} & fields):
        g = _ref_job(project, given.get("particles"))
        if g is not None and parse_ref(given.get("particles"))[1] == 0 and "images" not in type_holds(g.type, reg) \
                and _class_list((g.params or {}).get("classes")):
            ks_, im = _class_list(g.params["classes"]), images_of(project, g, reg)
            raise ValueError(f"{spec.type}: {g.name} aligned only class {', '.join(map(str, ks_))} of its particles, "
                             f"but {spec.type} takes the images without their poses: it would use every particle of "
                             f"{im.name}. Make a Select job of those classes first (the classification's gallery), "
                             f"or choose {im.name} if all of them are meant")
    return s, notes
