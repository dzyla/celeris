# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Joined particles (several particle jobs as one input: validate_connections, plan_join, make_join) and the map files
of a job (map_paths, map_file, local_resolution_path).
Moved from jobinputs.py; celeris.jobinputs re-exports every name.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np

from .project import Job, Project, class_table, has_classes
from .jobinputs_core import (
    _reg, holds, parse_ref, subset_ref, ref_list, resolve_particles, join_list, _fields, _class_list, resolution,
    _geometry, _ang
)
from .jobinputs_apply import _many_ref, _label


# ------------------------------------------------------------------------------------------------ joined particles
# One particles input given several jobs (the form's chooser: cards ticked together; api particles=[12, 15]; MCP a
# list): jobs.new_job joins them first, with a ParticleSets job (union by particle uid, the first job naming a
# particle wins; several extractions: an Extract of its own) made and run at once (a light job, a few seconds), and
# the new job takes that ParticleSets job as its input. Run at once, not queued ahead: what a ParticleSets job holds
# (its poses above all) is known only when it has run (AFTER_RUN), and a job made on it before that was made without
# its poses. So every job joined must have finished. The same join asked again takes the same finished ParticleSets
# job. InitialModel given selections of one 2D classification takes that Class2D job with the union of their classes
# (the class averages start the map, as with one selection).
JOIN_JOB_INPUTS = ("InitialModel",)    # plain job inputs that also join (its "2D classes or particles")


def joinable(spec, i) -> bool:
    """Whether an input takes several particle jobs, joined into one: one job's particles input (not a list input,
    not one that needs a refinement's half maps - CtfRefine, Polish), or InitialModel's 2D classes or particles."""
    return (not i.many and not i.setting and "poses" not in tuple(i.require) and "ParticleSets" in tuple(i.types)
            and (i.kind == "particles" or i.kind == "job" and spec.type in JOIN_JOB_INPUTS))


def _geom_text(g) -> str:
    box, apix = g
    return ", ".join(x for x in (f"{box} px" if box else "", f"{apix:.3f} Å/px" if apix else "")) or "box unknown"


def validate_connections(project: Project, spec, inputs: dict, settings: dict) -> tuple[dict, dict]:
    """Check connection counts before a join creates files. Canonical IDs catch repeated aliases too.

    Required scalar inputs are checked after apply(), which can supply poses from the particles. A many input
    stored in settings uses its default only when neither inputs nor settings gave it (an explicit [] clears it).
    """
    from .jobspec import input_limits
    ins, st = dict(inputs), dict(settings)
    # A scalar mask setting also represents one connection. Catch a list before coerce() turns it into a path.
    if "mask" in _fields(spec) and "mask" in st:
        mask = st["mask"]
        if isinstance(mask, (list, tuple)):
            if len(mask) > 1:
                raise ValueError(f"{spec.type}: mask takes one mask, not several")
            st["mask"] = mask[0] if mask else ""
        elif isinstance(mask, str) and re.fullmatch(r"\s*\d+(?:\s*[,;]\s*\d+)+\s*", mask):
            raise ValueError(f"{spec.type}: mask takes one mask, not several")
    for i in spec.inputs:
        limits = input_limits(spec, i)
        if i.name in ins:
            value = ins[i.name]
        elif i.setting:
            value = st.get(i.name, getattr(spec.settings(), i.name, None))
        else:
            continue
        refs = [r for raw in ref_list(value) if (r := _many_ref(project, spec, i, raw)) is not None] \
            if i.many else join_list(value)
        if refs is None:
            continue
        count = len(refs)
        maximum = limits["max_count"]
        if maximum is not None and count > maximum:
            raise ValueError(f"{spec.type}: {i.name} takes one job, not several" if maximum == 1 else
                             f"{spec.type}: {i.name} allows at most {maximum} connections (given {count})")
        if i.many and count < limits["min_count"]:
            raise ValueError(f"{spec.type}: input {i.name!r} is required: at least {limits['min_count']} "
                             f"connections (given {count})")
        if i.many and not limits["allow_repeats"]:
            seen = set()
            for r in refs:
                if r in seen:
                    raise ValueError(f"{spec.type}: {i.name} does not allow repeated connections ({r})")
                seen.add(r)
        if i.many:
            if i.name in ins:
                ins[i.name] = refs
                if i.setting:
                    st.pop(i.name, None)           # the input, including an empty list, owns this value
            elif i.setting:
                st[i.name] = refs
    return ins, st


def plan_join(project: Project, spec, i, refs: list, settings: dict | None = None, reg: dict | None = None) -> dict:
    """What several particle jobs given for one input come to, checked: raises ValueError with what to do instead
    (a job not finished, a 2D classification itself, different box or pixel size). Returns dict(kind "sets" (a
    ParticleSets join) or "classes" (InitialModel: one Class2D job and the union of its selections' classes), refs
    (normalised: "12", "25:2"), jobs, box, apix, particles (union by uid), overlap (particles in more than one job),
    poses (the job all of them take their poses from, or None), poses_why, class2d / classes ("classes" kind), text)."""
    reg = reg or _reg()
    st = dict(settings or {})
    norm, jobs = [], []
    from .jobinputs_apply import check_class_range, zero_class
    from .jobinputs_core import input_refusal
    for r in refs:
        zero_class(spec, i, r)
        jr, k = parse_ref(subset_ref(project, r))
        j = project.job(jr)
        if k:                                       # every class named exists (a class out of range joined nothing)
            check_class_range(project, spec, i.name, [k], j)
        why = input_refusal(project, spec, i, j, reg)   # every member as it would be alone (a ModeMaps path holds
        if why:                                         # no particles: joined, it added none)
            raise ValueError(why)
        if j.type not in tuple(i.types):
            raise ValueError(f"{spec.type}: {i.name} takes {'/'.join(i.types)} jobs, not {j.name}")
        if j.status != "finished":
            raise ValueError(f"{j.name} is {j.status}: particle jobs are joined (a ParticleSets job, run when this job is "
                             f"made) only when each of them has finished. Choose it alone, or join once it has finished")
        if "images" not in holds(project, j, reg) and "poses" not in holds(project, j, reg):
            raise ValueError(f"{j.name} is a 2D classification, not particles: join selections of its classes (Select "
                             f"jobs of its gallery)" if j.type == "Class2D" else f"{j.name} holds no particles")
        ref = f"{j.id}:{k}" if k else str(j.id)
        if ref not in norm:
            norm.append(ref)
            jobs.append((j, k))
    if len(norm) < 2:
        raise ValueError(f"{spec.type}: {i.name}: give two or more different particle jobs to join")
    geo = []
    for j, k in jobs:
        resolve_particles(project, f"{j.id}:{k}" if k else j.id, reg)         # (refuses a class of a job without)
        geo.append(_geometry(project, j, project.summary_of(j), reg))
    # Compare every known dimension, even when the first dataset has no geometry in its summary.
    known = [None, None]
    owners = [None, None]
    for (j, _), g in zip(jobs, geo):
        mismatch = next((d for d in (0, 1) if g[d] and known[d] and
                         (int(g[d]) != int(known[d]) if d == 0 else abs(g[d] - known[d]) > 1e-4 * known[d])), None)
        if mismatch is not None:
            first, g0 = owners[mismatch]
            raise ValueError(f"{spec.type}: the particles of {first.name} ({_geom_text(g0)}) and {j.name} "
                             f"({_geom_text(g)}) differ in box or pixel size: they cannot be joined. Extract them with the "
                             f"same box and pixel size first")
        for d in (0, 1):
            if g[d] and known[d] is None:
                known[d], owners[d] = g[d], (j, g)
    box = next((int(g[0]) for g in geo if g[0]), None)
    apix = next((float(g[1]) for g in geo if g[1]), None)
    out = dict(kind="sets", refs=norm, jobs=[j for j, _ in jobs], box=box, apix=apix)
    # InitialModel on selections of one 2D classification: that classification with their classes
    fields = _fields(spec)
    if "Class2D" in tuple(i.types) and {"classes", "start"} <= fields \
            and str(st.get("start") or "auto").lower() in ("auto", "classes") \
            and all(j.type == "Select" and not k and j.params.get("classes") and not j.params.get("mapscore")
                    for j, k in jobs):
        srcs = {int(j.params.get("source") or 0) for j, _ in jobs}
        c2 = project.job(srcs.pop()) if len(srcs) == 1 else None
        if c2 is not None and c2.type == "Class2D":
            ks = sorted({int(x) for j, _ in jobs for x in j.params["classes"]})
            n = sum(int(c.get("particles") or 0) for c in class_table(project.summary_of(c2)) if int(c.get("cls", 0)) in ks)
            out.update(kind="classes", class2d=c2, classes=ks, particles=n or None, poses=None, overlap=0,
                       text=f"2D classes {', '.join(map(str, ks))} of {c2.type} {c2.id:03d} (the classes of "
                            f"{', '.join(f'{j.type} {j.id:03d}' for j, _ in jobs)}): the map starts from their class "
                            "averages" + (f" · {n:,} particles" if n else "") + f" · {_geom_text((box, apix))}")
            return out
    from .particlesets import _resolve
    ins = [_resolve(project, r) for r in norm]
    allu = np.concatenate([x["uids"] for x in ins])
    n = len(np.unique(allu))
    q = [x["poses"] for x in ins]
    poses = q[0] if q[0] is not None and all(x is not None and x.id == q[0].id for x in q) else None
    if poses is not None:
        why = ""
    elif any(x is not None for x in q):
        names = sorted({f"{x.type} {x.id:03d}" for x in q if x is not None})
        why = ("their poses come from different jobs (" + ", ".join(names) + ")") if len(names) > 1 \
            else "not every one of them has poses"
    else:
        why = "none of them has 3D poses"
    out.update(particles=n, overlap=int(len(allu) - n), poses=poses, poses_why=why)
    parts = [f"{n:,} particles joined (each particle once" + (f"; {out['overlap']:,} in more than one job)"
                                                             if out["overlap"] else ")")]
    if poses is not None:
        qr = resolution(project.summary_of(poses))
        parts.append(f"poses from {poses.type} {poses.id:03d}" + (f" ({_ang(qr)})" if qr else ""))
    else:
        parts.append(f"no common poses ({why}): the job starts without poses")
    parts.append(_geom_text((box, apix)))
    parts.append("a ParticleSets job joins them when this job is made")
    out["text"] = " · ".join(parts)
    return out


def _same_join(p: dict, want: dict) -> bool:
    return not p.get("subset_of") and all(
        ([str(x) for x in p.get(k) or []] == [str(x) for x in v]) if isinstance(v, list) else p.get(k) == v
        for k, v in want.items())


def join_classes(spec, i, plan: dict, settings: dict) -> list:
    """The classes of a join of 2D selections of one Class2D (plan_join kind "classes"), refused when the settings
    list other classes (make_join and jobs.check_job alike)."""
    had = _class_list((settings or {}).get("classes"))
    if had and had != plan["classes"]:
        raise ValueError(f"{spec.type}: {i.name} joins the classes {', '.join(map(str, plan['classes']))} of "
                         f"{plan['class2d'].name}, but {_label(spec, 'classes')} says {', '.join(map(str, had))}: "
                         f"leave it empty, or choose {plan['class2d'].name} itself with the classes listed")
    return list(plan["classes"])


def make_join(project: Project, spec, inputs: dict, settings: dict, reg: dict | None = None,
              log=None) -> tuple[dict, dict, list]:
    """jobs.new_job's first step: every joinable input given several jobs becomes one job - a ParticleSets join made
    and run now (or the finished one made before for the same jobs), or for InitialModel on selections of one 2D
    classification that Class2D job with their classes. Returns (inputs, settings, jobs made here: undo_join removes
    them when the job itself cannot be made)."""
    from .jobspec import params_of
    reg = reg or _reg()
    ins, st, made = dict(inputs or {}), dict(settings or {}), []
    for i in spec.inputs:
        if i.name not in ins or i.many or i.setting:
            continue
        L = join_list(ins[i.name])
        if L is None:
            continue
        if len(L) <= 1:
            ins[i.name] = L[0] if L else None
            continue
        if not joinable(spec, i):
            raise ValueError(f"{spec.type}: {i.name} takes one job, not several ({', '.join(L)})")
        p = plan_join(project, spec, i, L, st, reg)
        if p["kind"] == "classes":
            ins[i.name], st["classes"] = p["class2d"].id, join_classes(spec, i, p, st)
            continue
        from .particlesets import ParticleSetsSettings, particlesets_job, run_particlesets
        s = ParticleSetsSettings(particles=tuple(p["refs"]))
        want = json.loads(json.dumps({k: v for k, v in params_of(s).items() if k != "settings_version"}))
        old = next((project.job(int(r.id)) for r in project.jobs("ParticleSets").itertuples()
                    if r.status == "finished" and _same_join(json.loads(r.params), want)), None)
        if old is None:
            ps = particlesets_job(project, s)
            project.update_params(ps, joined_for=spec.type)
            made.append(ps.id)
            try:
                run_particlesets(project, ps, log=log or (lambda *a: None))
            except Exception as e:                  # noqa: BLE001 - said as the job's refusal
                undo_join(project, made)
                raise ValueError(f"{spec.type}: joining {', '.join(j.name for j in p['jobs'])} failed: {e}") from e
            old = project.job(ps.id)
        ins[i.name] = old.id
    return ins, st, made


def undo_join(project: Project, made: list):
    """The ParticleSets jobs make_join made for a job that then could not be made, with the extraction / micrographs
    jobs they made, to Trash/ (best effort)."""
    for jid in reversed(made or []):
        try:
            extra = [int(r.id) for r in project.jobs().itertuples()
                     if json.loads(r.params).get("made_by") == jid and json.loads(r.params).get("joined") == jid]
            project.delete_job(jid, force=True)
            for x in sorted(extra, reverse=True):       # the Extract (made after its stand-in MotionCtf) first
                project.delete_job(x, force=True)
        except Exception:                           # noqa: BLE001 - a leftover job is harmless (reused next time)
            pass


# The map files of every job type that holds a map, best first: "map" is what a consumer starts from (the map before
# masking where there is one), "masked" what a viewer shows first. Jobs with classes have them per class (classNN_).
DEFAULT_MAP = ("map_nomask.mrc", "map.mrc", "composite_map.mrc", "sharpened.mrc")
MAP_NAMES = {
    "Sharpen": ("sharpened.mrc",),                       # the sharpened map (whole box)
    "DensityModify": ("map.mrc",),                       # the modified map, sharpened (whole box)
    "MultiBody": ("composite_map.mrc", "map_nomask.mrc", "map.mrc"),
    "TemplateMatch": ("map.mrc",),                       # the template at full resolution (template.mrc: its search copy)
    "ImportMap": ("map.mrc",),
}
MASKED_NAMES = {"Sharpen": ("sharpened_masked.mrc", "sharpened.mrc"), "DensityModify": ("map_masked.mrc", "map.mrc")}


def map_class(job: Job, cls: int = 0, summary: dict | None = None) -> int:
    """The class cls means for a job with classes (0: the one with most particles); 0 for a job with one map."""
    if not has_classes(job):
        return 0
    if cls:
        return int(cls)
    try:
        cl = class_table(summary if summary is not None else json.load(open(os.path.join(job.path, "summary.json"), encoding="utf-8")))
        return int(max(cl, key=lambda c: c.get("particles") or 0)["cls"]) if cl else 1
    except (OSError, ValueError):
        return 1


def map_paths(job: Job, cls: int = 0, project: Project | None = None) -> dict:
    """The files of a job's map, for every job type that holds one (class cls of a job with classes; 0: the largest):
    dict(map, masked, half1, half2, mask (paths or None), cls). A Sharpen job's half maps are those of the job it
    sharpened (found when project is given). An InitialModel with several models finished before the class layout:
    model cls's map_nomask_<cls>.mrc ..."""
    k = map_class(job, cls)
    pre = f"class{k:02d}_" if k else ""

    def first(names):
        return next((p for p in (job.find(n) for n in names) if p), None)
    if not k and cls and job.type == "InitialModel" and job.find(f"map_nomask_{int(cls)}.mrc"):
        x = f"_{int(cls)}"
        return dict(map=job.find(f"map_nomask{x}.mrc"), masked=job.find(f"map{x}.mrc"), cls=int(cls),
                    half1=job.find(f"half1_unfil{x}.mrc"), half2=job.find(f"half2_unfil{x}.mrc"),
                    mask=job.find(f"mask{x}.mrc"))
    if pre:
        names, masked = (pre + "map_nomask.mrc", pre + "map.mrc"), (pre + "map.mrc", pre + "map_nomask.mrc")
    else:
        names = MAP_NAMES.get(job.type, DEFAULT_MAP)
        masked = MASKED_NAMES.get(job.type, ("map.mrc",) + names)
    out = dict(map=first(names), masked=first(masked), cls=k, mask=job.find(pre + "mask.mrc"))
    for h in (1, 2):
        out[f"half{h}"] = first((f"{pre}half{h}_unfil.mrc", f"{pre}half{h}.mrc"))
    if job.type == "Sharpen" and not (out["half1"] and out["half2"]) and project is not None \
            and job.params.get("refine") not in (None, ""):
        src = map_paths(project.job(job.params["refine"]), int(job.params.get("cls") or 0), project)
        out["half1"], out["half2"] = src["half1"], src["half2"]
    return out


def local_resolution_path(job: Job, cls: int = 0, project: Project | None = None) -> str | None:
    """The local-resolution map (A per voxel) of a job's map, or None - every reader of them goes through here: the
    job's own (classNN_localres.mrc of a class; a refinement with local_res, a Sharpen job, a Class3D / HeteroRefine
    class), else (project given) the newest finished Sharpen job of that map and class that wrote one."""
    k = map_class(job, cls)
    pre = f"class{k:02d}_" if k else ""
    p = job.find(pre + "localres.mrc")
    if p or project is None or job.type == "Sharpen":
        return p
    rows = project.jobs()
    if rows is None or not len(rows):
        return None
    for r in rows.sort_values("id", ascending=False).itertuples():
        if r.type != "Sharpen" or r.status != "finished":
            continue
        prm = json.loads(r.params) if isinstance(r.params, str) else (r.params or {})
        if str(prm.get("refine")) != str(job.id) or int(prm.get("cls") or 0) != int(cls or 0):
            continue
        p = project.job(int(r.id)).find("localres.mrc")
        if p:
            return p
    return None


def map_file(job: Job, cls: int = 0, nomask: bool = False) -> str | None:
    """The map file of a job with a map (class cls of a job with classes; 0: the largest class), or None: the masked
    map first (what a viewer shows); nomask: the map before masking first."""
    m = map_paths(job, cls)
    return (m["map"] or m["masked"]) if nomask else (m["masked"] or m["map"])
