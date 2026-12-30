# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The frame of a map and of 3D poses: one identity per coordinate frame.

Poses belong to the map they were found against: orientations and shifts of a refinement are right for that
refinement's map and for every map made at those poses, and wrong for a map that was turned, moved, mirrored or found
on its own. Whether poses may start a job on a given map is therefore one question - are they in the same frame? -
and it is answered here by comparing frame ids, never by which job a reference names.

    frame id   a string naming one coordinate frame: "j42" (the frame job 42 set), "j42.2" (the frame of class 2 of
               a job whose classes each have their own: several ab initio models, a HeteroRefine that searched all
               orientations against each of its references)
    None       no known frame: a file from outside the project, a job with a frame per class when no class is named

Every job that writes a map or poses records its frame when it has run (`record`: frames.json in the job folder -
the id per class and per map file, and, when the job turned its start into a new frame, where it came from and the
rotation). Before a job has run, and for a job without a record, the same rule derives it from the settings
(`_derive`), so a chain made ahead of its runs is judged as it will be.

The rule per job type (RULES):

    | job | frame of its map / poses |
    |---|---|
    | InitialModel | its own; one per model when it builds several independently (seeds "independent", no relaxed symmetry) |
    | ImportMap, ModelMap, imported poses, any job not listed | its own |
    | TemplateMatch | its template's |
    | Reconstruct, Subtract (not re-centred), SymExpand, Modes3D, ParticleSets | its poses' (of the classes it takes) |
    | Sharpen, DensityModify, Polish, CtfRefine, Select | its source's |
    | LocalRefine | its poses'; its own when its start map is not in their frame |
    | Refine3D | its poses' (else its reference's, else its own); its own when it turned or moved the start into the symmetry frame (in this run or an earlier Live round) or relaxed its symmetry to a Cn (maps and poses turned onto the axis kept), when it is helical, and when its start map is not in its poses' frame |
    | Class3D | its poses' (else its reference's, else one per class); its own when its start map is not in its poses' frame |
    | HeteroRefine | one per class of its own for helical classes; else its poses' (one per class of its own when they have no one frame); one per class - each reference's - when it searches all orientations from the references (not when its classes start from a classification at the poses) |
    | VolumeTools | resample / filter / invert / symmetrize / stats / amplify / attenuate / a crop_pad about the centre with no shift: its map's; align: the reference's; flip_hand, shift, the rest: its own |
    | Subtract re-centred or revert; Reconstruct with align_classes; MultiBody | its own (a Subtract of poses whose classes are each in a frame of their own: one per class of its own) |
    | a job reconstructing a re-centring Subtract's images (Reconstruct, Refine3D, Class3D, LocalRefine, HeteroRefine, Modes3D) | its own, the region's ("j42@<the rule's id>": classes apart as the rule keeps them) |

A file is in a known frame only when the record of the finished job whose folder holds it names it, by its path in
that folder (`frame_of_file`: the folder decides, never a number at the start of a file name; a file the record does
not name - an intermediate map, a file of a job without a record - has no known frame). Where a frame is not tracked
for certain, a job gets one of its own: poses are then not reused unasked.

A start map named by a reference job is every map that job can start a job with (`reference_frames`: its own, the
map behind a Subtract / SymExpand / revert, the whole particle's map behind a LocalRefine); the poses job's own map
with no class is that of the class its particles are in, not known when its classes have no one frame and the class is
not known.

Before a job has run its frame is predicted from its settings; a job made on that prediction checks it again when it
runs (jobinputs_apply.upstream_poses_refusal)."""
from __future__ import annotations

import json
import os
import re

from .jobrules import FRAME_CARRY, FRAME_STARTS, REGION_MAKERS, WHOLE_MAP_READERS  # noqa: F401

RECORD = "frames.json"
EMPTY = (None, "", 0, "0", "none", "None")
CARRY = FRAME_CARRY                 # type -> the parameter carried (jobrules)
SAME_GRID_OPS = ("resample", "filter", "invert", "symmetrize", "stats", "amplify", "attenuate")   # VolumeTools
#                 operations that keep the map's frame (voltools: the same grid, values changed or copied)
STARTS = FRAME_STARTS               # jobs whose poses' frame holds only when their start map shares it (jobrules)


def own(job, cls: int = 0) -> str:
    return f"j{job.id}" + (f".{int(cls)}" if cls else "")


def _ref(project, v, cls: int = 0):
    """(job, class) of a reference "12", "12:2" or 12 (a subset reference of a ParticleSets resolved)."""
    from .jobinputs_core import parse_ref, subset_ref
    jr, k = parse_ref(subset_ref(project, v))
    return project.job(jr), int(k or cls or 0)


def recorded(job) -> dict | None:
    try:
        with open(os.path.join(job.path, RECORD), encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d.get("frames"), dict) else None
    except (OSError, ValueError, AttributeError):
        return None


def frame(project, job, cls: int = 0, _seen: frozenset = frozenset()) -> str | None:
    """The frame id of a job's map / poses (class cls of a job with a frame per class; 0: the job's one frame, None
    when its classes have each their own). The record of a finished job, else derived by RULES."""
    rec = recorded(job) if job.status == "finished" else None
    if rec is not None:
        fr = rec["frames"]
        return fr.get(str(int(cls or 0)), fr.get("0"))
    return _derive(project, job, int(cls or 0), _seen)


def _of(project, v, cls, seen) -> str | None:
    try:
        j, k = _ref(project, v, cls)
    except (KeyError, ValueError, TypeError):
        return None
    return frame(project, j, k, seen)


def _derive(project, job, cls: int, seen: frozenset) -> str | None:
    if job.id in seen:
        return None
    seen = seen | {job.id}
    f = _rule(project, job, cls, seen)
    if f is not None and _in_region(project, job):
        return f"{own(job)}@{f}"                 # (the region's frame: its own, classes apart as the rule keeps them)
    return f


def _rule(project, job, cls: int, seen: frozenset) -> str | None:
    p, t = job.params or {}, job.type
    has = lambda k: p.get(k) not in EMPTY                               # noqa: E731
    if t in STARTS and has("poses") and _start_elsewhere(project, job, p, seen):
        return own(job)                          # (poses of one frame, a start map of another: where the result ends
    #                                              up - the poses' frame, the map's, between - is not known)
    if t == "Subtract" and (p.get("revert") or _recentres(job)):
        if _classes_apart(project, p):
            return own(job, cls) if cls else None    # (rows of classes in frames of their own keep them apart)
        return own(job)                          # (re-centred: the images hold the region at their centre; revert: the
    #                                              poses carried back out of a region frame)
    if t == "Reconstruct" and str(p.get("align_classes") or "").strip():
        return own(job)                          # (each class's poses turned by an operator onto one site)
    if t in CARRY:
        if not has(CARRY[t]):
            return own(job)
        if CARRY[t] == "poses":
            return _poses(project, job, p, seen, cls)
        return _of(project, p[CARRY[t]], cls or int(p.get("cls") or 0), seen)
    if t == "InitialModel":
        if independent_models(p):
            return own(job, cls) if cls else None
        return own(job)
    if t == "TemplateMatch":
        if has("template_file"):                 # (the file wins over a template job: tm2d reads it first)
            return frame_of_file(project, p["template_file"]) or own(job)
        if has("template"):
            return _of(project, p["template"], int(p.get("template_class") or 0), seen)
        return own(job)
    if t == "Refine3D":
        if _turned(project, job, p) or _helical_moved(project, job, p):
            return own(job)
        if has("poses"):
            return _poses(project, job, p, seen)
        if has("reference"):
            return _of(project, p["reference"], int(p.get("reference_class") or 0), seen)
        if has("reference_map"):
            return frame_of_file(project, p["reference_map"]) or own(job)
        return own(job)
    if t == "Class3D":
        if has("poses"):
            return _poses(project, job, p, seen)
        if has("reference"):
            return _of(project, p["reference"], int(p.get("reference_class") or 0), seen)
        return own(job, cls) if cls else None
    if t == "HeteroRefine":
        refs = [str(r) for r in (p.get("references") or ())]
        if _helical_rise(p):
            return own(job, cls) if cls else None  # (helical classes: each reference's axis may be put on z, the
        #                                            segments searched per class - a frame of its own per class)
        if has("poses") and (not p.get("global_search", True) or not refs
                             or _hetero_start(project, job, p, refs) == "classes"):
            f = _poses(project, job, p, seen)    # (classes started from the map at the poses, kept there; poses of
            return f if f is not None else (own(job, cls) if cls else None)   # no one frame: each class its own)
        ids = [(_of(project, r, 0, seen) if r.split(":")[0].isdigit() else None if r in ("decoy", "lattice") else
                frame_of_file(project, r)) or own(job, (i if r in ("decoy", "lattice") else refs.index(r)) + 1)
               for i, r in enumerate(refs)]
        ids = [own(job, i + 1) if "@" in f else f for i, f in enumerate(ids)]   # (a region's map: moved into the
        #                                                                         consensus frame by the worker)         # (a decoy, a lattice: a frame of that class's own; one file
        #                                             given twice: one frame)
        if cls:
            return ids[cls - 1] if cls <= len(ids) else own(job, cls)
        return ids[0] if ids and len(set(ids)) == 1 else None
    if t == "VolumeTools":
        op = str(p.get("operation") or "").strip().lower()
        src = (lambda: _of(project, p["map"], int(p.get("cls") or 0), seen) if has("map") else
               (frame_of_file(project, p["map_path"]) if has("map_path") else None))
        if op in SAME_GRID_OPS or (op == "crop_pad" and _centred_crop(project, job, p)):
            return src() or own(job)
        if op == "align":
            ref = _of(project, p["reference"], 0, seen) if has("reference") else (
                frame_of_file(project, p["reference_path"]) if has("reference_path") else None)
            return ref or own(job)
        return own(job)
    return own(job)


def _start_elsewhere(project, job, p, seen) -> bool:
    """A job given poses and a start map (`reference`, `reference_map`) that is not known to be in the poses' frame."""
    starts = []
    if p.get("reference_map") not in EMPTY:      # (a file replaces the reference job's map, whichever job is named)
        starts.append(frame_of_file(project, p["reference_map"]))
    elif p.get("reference") not in EMPTY:
        try:
            q, _ = _ref(project, p["poses"])
            ks = []
            for key in ("poses_classes", "classes"):
                v = p.get(key)
                if isinstance(v, (list, tuple)) and v:
                    ks = sorted({int(x) for x in v})
                    break
            if not ks and p.get("particles") not in EMPTY:
                from .jobinputs_core import poses_classes
                ks = sorted(poses_classes(project, _ref(project, p["particles"])[0], q))
            starts += reference_frames(project, p["reference"], int(p.get("reference_class") or 0), q, ks,
                                       bool(p.get("search_new")), seen, job.type in WHOLE_MAP_READERS
                                       and (job.type != "LocalRefine" or p.get("subtract", True) not in EMPTY))
        except (KeyError, ValueError, TypeError):
            starts.append(None)
    if not starts:
        return False
    pf = _poses(project, job, p, seen)
    return any(not same_frame(f, pf) for f in starts)




def reference_frames(project, v, cls: int = 0, q=None, classes=(), search_new: bool = False,
                     seen: frozenset = frozenset(), whole: bool = True) -> list:
    """The frame ids of the maps a reference job v (class cls) can start a job with: its own, and that of the job
    whose map goes with it (jobs.map_job: behind a Subtract or SymExpand, a revert's subtraction) and of the whole
    particle's map behind it (jobs.whole_map_job: behind a LocalRefine - Class3D's consensus, a subtraction - and the
    half maps a subtraction reads, subtract.subtraction_map_job; `whole`, for the jobs that read them:
    WHOLE_MAP_READERS). v the
    poses job q itself with no class: the class read is the largest of its particles' - of `classes` (those taken, else
    traced); with no one frame of q and no class known, or search_new (the newcomers' class column reads class 1), not
    known (None)."""
    j, k = _ref(project, v, cls)
    ks = [k]
    if q is not None and j.id == q.id and not k and frame(project, q, 0, seen) is None:
        if search_new or not classes:
            return [None]
        ks = [int(c) for c in classes]
    from .jobs_refine3d import map_job, whole_map_job
    from .subtract import subtraction_map_job
    out = []
    for k_ in ks:
        out.append(frame(project, j, k_, seen))
        for f in (map_job, whole_map_job, subtraction_map_job) if whole else (map_job,):
            try:
                m = f(project, j.id)
            except (KeyError, ValueError):
                continue
            if m.id != j.id:
                out.append(frame(project, m, k_, seen))
    return out


def _classes_apart(project, p) -> bool:
    """Whether the poses a job was given (`poses`) are of classes each in a frame of their own (jobinputs_apply.
    separate_frames: independent ab initio models, classes searched against references in different frames)."""
    if p.get("poses") in EMPTY:
        return False
    try:
        from .jobinputs_apply import separate_frames
        return bool(separate_frames(project, _ref(project, p["poses"])[0])[0])
    except Exception:                           # noqa: BLE001 - not known: as if apart
        return True


def independent_models(p: dict) -> bool:
    """Whether an InitialModel's settings build several models each in a frame and hand of its own: n_models > 1,
    seeds "independent", no relaxed symmetry (abinitio.run's independent_models; consensus seeds and a relaxation
    share the consensus frame)."""
    rf = str(p.get("relax_from") or "").strip().upper()
    relaxed = bool(rf) and rf != "C1" and str(p.get("sym") or "C1").strip().upper() == "C1"
    return int(p.get("n_models") or 1) > 1 and str(p.get("seeds") or "independent") == "independent" and not relaxed


def _recentres(job) -> bool:
    """A Subtract that re-centres its images on the region (not a revert)."""
    p = job.params or {}
    return job.type == "Subtract" and not p.get("revert") and p.get("recentre", True) not in EMPTY \
        and p.get("recentre") is not False


def _in_region(project, job) -> bool:
    """Whether a job reconstructs a re-centring Subtract's images (subtract.images_frame): its maps hold the region at
    their centre, not where the poses it was given put it - a frame of its own (a finished job's summary `frame` of
    kind region says the same: frames.frame_of)."""
    if job.type not in REGION_MAKERS:
        return False
    try:
        if job.status == "finished":
            f = (project.summary_of(job) or {}).get("frame")
            if isinstance(f, dict) and f.get("kind") == "region":
                return True
        v = (job.params or {}).get("particles")
        if v in EMPTY or isinstance(v, (list, tuple)):
            return False
        from .jobs_hetero import _image_source
        im = _image_source(project, _ref(project, v)[0])
        return im is not None and _recentres(im)
    except Exception:                           # noqa: BLE001 - not known: the rule of its type
        return False


def _helical_rise(p) -> bool:
    v = p.get("helical_rise_a")
    try:
        return any(float(x or 0) > 0 for x in (v if isinstance(v, (list, tuple)) else (v,)))
    except (TypeError, ValueError):
        return False


def _helical_moved(project, job, p) -> bool:
    """A helical Refine3D: its start map and poses may be put on the helical axis (helical.start_map_and_poses:
    turned, moved, maybe mirrored) in any of its rounds (Live), or it started from a cylinder / lattice - always a
    frame of its own (a frame not tracked is never taken for its input's)."""
    return _helical_rise(p)


def _hetero_start(project, job, p, refs) -> str:
    """HeteroRefine's start as it ran (summary start), else as jobs_hetero.hetero_start will choose it from the
    settings (auto: classes when every reference is the same map, poses given, not helical, no focus mask)."""
    if job.status == "finished":
        st = (project.summary_of(job) or {}).get("start")
        if st:
            return str(st)
    st = str(p.get("start") or "references")
    if st == "auto":
        can = p.get("poses") not in EMPTY and not _helical_rise(p) and not str(p.get("focus_mask") or "").strip() \
            and not any(r in ("decoy", "lattice") for r in refs)
        return "classes" if can and len(set(refs)) == 1 else "references"
    return st


def _centred_crop(project, job, p) -> bool:
    """A VolumeTools crop_pad whose new box is centred on the old one (centre_on none, no shift asked; the summary's
    crop_centre_px once it has run)."""
    if job.status == "finished":
        c = (project.summary_of(job) or {}).get("crop_centre_px")
        if isinstance(c, (list, tuple)):
            return all(abs(float(x)) < 1e-6 for x in c)
    return str(p.get("centre_on") or "none") == "none" and not any(
        float(p.get(k) or 0) for k in ("shift_x", "shift_y", "shift_z"))


def _poses(project, job, p, seen, cls: int = 0) -> str | None:
    """The frame of the poses a job was given (its `poses`): of the one class it names (`poses_classes` / `classes`,
    the classes of the poses job it took), else the poses job's one frame; where that job has a frame per class and
    none is named, the classes its particles are in, traced by uid (jobinputs.poses_classes)."""
    for key in ("poses_classes", "classes"):
        v = p.get(key)
        ks = sorted({int(x) for x in v}) if isinstance(v, (list, tuple)) and v else []
        if ks:
            ids = {_of(project, p["poses"], k, seen) for k in ks}
            return ids.pop() if len(ids) == 1 else None
    f = _of(project, p["poses"], cls, seen)
    if f is None and p.get("particles") not in EMPTY:
        try:
            from .jobinputs_core import poses_classes
            q, _ = _ref(project, p["poses"])
            pj, _ = _ref(project, p["particles"])
            ids = {frame(project, q, k, seen) for k in poses_classes(project, pj, q)}
            return ids.pop() if len(ids) == 1 else None
        except (KeyError, ValueError, TypeError):
            return None
    return f


def _turned(project, job, p) -> bool:
    """Whether a Refine3D turned or moved its start map and poses into the frame of its symmetry: its summary's
    symmetry_frame when it has run (not kept_frame, or the map moved onto its symmetry centre - also after the two C1
    iterations of the fallback), or `frame_turned` (an earlier Live round did, later rounds went on in that frame);
    or a symmetry relaxation that turned maps and poses onto the axis it kept (sym_relax.frame); before, whether it
    will look for one (align_symmetry with a group the start does not have) or relax to a Cn (sym_relax)."""
    if job.status == "finished":
        summ = project.summary_of(job) or {}
        sf = summ.get("symmetry_frame")
        return bool(summ.get("frame_turned")) or symmetry_moved(sf) or bool((summ.get("sym_relax") or {}).get("frame"))
    if p.get("sym_relax") and str(p.get("relax_to") or "C1").strip().upper() != "C1":
        return True                              # (a relaxation to Cn turns maps and poses onto the axis kept)
    sym = str(p.get("sym") or "C1").upper()
    if not p.get("align_symmetry", True) or sym == "C1":
        return False
    src = p.get("poses") if p.get("poses") not in EMPTY else p.get("reference")
    try:
        from .voltools import map_symmetry
        return src in EMPTY or str(map_symmetry(project, _ref(project, src)[0]) or "C1").upper() != sym
    except Exception:                           # noqa: BLE001 - not known: a frame of its own
        return True


def symmetry_moved(sf) -> bool:
    """A Refine3D summary's symmetry_frame record says the start map and its poses were turned (not kept_frame) or
    moved onto the symmetry centre (centre.moved, in the first search or after the fallback's C1 iterations)."""
    if not isinstance(sf, dict):
        return False
    if not sf.get("kept_frame"):
        return True
    return any(isinstance(c, dict) and c.get("moved") for c in (sf.get("centre"), (sf.get("after_c1") or {}).get("centre")))


def job_of_file(project, path: str):
    """The job whose folder holds this file (None: outside the project, or in no job's folder). The folder decides:
    a file elsewhere whose name starts with a job's number is not that job's."""
    path = str(path)
    full = os.path.realpath(path if os.path.isabs(path) else os.path.join(str(project.root), path))
    root = os.path.realpath(str(project.root))
    if not full.startswith(root + os.sep):
        return None
    d = os.path.dirname(full)
    while d.startswith(root + os.sep):
        try:
            j = project.job(os.path.basename(d))
            if os.path.realpath(j.path) == d and j.name == os.path.basename(d):
                return j
        except (KeyError, ValueError):
            pass
        d = os.path.dirname(d)
    return None


def frame_of_file(project, path: str) -> str | None:
    """The frame id of a map file as its job's record names it (by its path in the job folder). None for a file
    outside the project's job folders, of a job that has not finished (a partial file), of a job without a record, or
    one the record does not name (an intermediate map: a start map written before a turn into the symmetry frame). A
    link is judged by the file it points to."""
    j = job_of_file(project, path)
    if j is None or j.status != "finished":
        return None
    rec = recorded(j)
    if rec is None:
        return None
    full = os.path.realpath(str(path) if os.path.isabs(str(path)) else os.path.join(str(project.root), str(path)))
    return (rec.get("files") or {}).get(_rel(j, full))


def _rel(job, full: str) -> str:
    """A file's path in its job's folder ("maps/j006_map.mrc"), "/" between folders."""
    return os.path.relpath(full, os.path.realpath(job.path)).replace(os.sep, "/")


def poses_frame(project, q, classes=()) -> str | None:
    """The frame the poses of job q are in (those of these classes: one frame, or None when they differ)."""
    ids = {frame(project, q, int(c)) for c in classes} if classes else {frame(project, q, 0)}
    return ids.pop() if len(ids) == 1 else None


def same_frame(a: str | None, b: str | None) -> bool:
    """Two frame ids name one frame. An unknown frame (None) is the same as nothing."""
    return a is not None and a == b


def record(project, job) -> dict | None:
    """Write the frame record of a job that has run: {"frames": {class: id}, "files": {map file: id},
    "turned": {...}}. Called for every job by project.logged; a job without a map or poses writes none."""
    from .jobinputs_join import map_paths
    from .project import class_table
    try:
        summ = project.summary_of(job)
        ks = sorted({int(c["cls"]) for c in class_table(summ) if c.get("cls")})
    except Exception:                           # noqa: BLE001
        summ, ks = {}, []
    files, frames = {}, {}
    for k in [0] + ks:
        fid = _derive(project, job, k, frozenset())
        frames[str(k)] = fid
        try:
            m = map_paths(job, k, project) if (k or not ks) else {}
        except Exception:                       # noqa: BLE001
            m = {}
        for key in ("map", "masked", "half1", "half2"):
            f = m.get(key)
            if f and os.path.realpath(f).startswith(os.path.realpath(job.path) + os.sep):
                files[_rel(job, os.path.realpath(f))] = fid
    has_poses = False
    try:
        has_poses = "rot" in project.table(job, "particles").columns
    except Exception:                           # noqa: BLE001
        pass
    if not files and not has_poses and job.type not in ("TemplateMatch",):
        return None
    rec = dict(frames=frames, files=files)
    sf = summ.get("symmetry_frame")
    relax = (summ.get("sym_relax") or {}).get("frame") if isinstance(summ.get("sym_relax"), dict) else None
    if job.type == "Refine3D" and (symmetry_moved(sf) or summ.get("frame_turned") or relax):
        p = job.params or {}
        src = p.get("poses") if p.get("poses") not in EMPTY else p.get("reference")
        sf = sf if isinstance(sf, dict) else {}
        cen = [c.get("applied_a") for c in (sf.get("centre"), (sf.get("after_c1") or {}).get("centre"))
               if isinstance(c, dict) and c.get("moved")]
        rec["turned"] = {"from": _of(project, src, 0, frozenset({job.id})) if src not in EMPTY else None,
                         "rotation": None if sf.get("kept_frame") else sf.get("rotation"),
                         "rotation_deg": None if sf.get("kept_frame") else sf.get("rotation_deg"),
                         "centre_moved_a": cen or None, "in_round": summ.get("frame_turned"),
                         "relax_rotation": relax.get("rotation") if isinstance(relax, dict) else None}
    tmp = os.path.join(job.path, RECORD + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rec, f)
    from . import pathmap
    pathmap.replace(tmp, os.path.join(job.path, RECORD))
    return rec
