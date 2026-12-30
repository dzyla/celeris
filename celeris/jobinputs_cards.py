# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The dashboard's input chooser: cards, candidates, resolve_text, particle counts, and the prefill of a new job's
inputs (newest alignment, routes for symmetry copies).
Moved from jobinputs.py; celeris.jobinputs re-exports every name.
"""
from __future__ import annotations

import re

import numpy as np

from .project import Job, Project, class_table, has_classes
from .jobinputs_core import (
    Cached, _reg, one_registry, type_holds, holds, input_refusal, parse_ref, images_of, poses_of, _own_poses, poses_lineage, poses_candidates, poses_via_text, ab_drew, drawn_uids, drawn_from,
    refinement_behind, resolve_particles, join_list, _fields, _f, resolution, _geometry, _ang, _empty, _uids
)
from .jobinputs_apply import KEEPS_CLASSES, inherited_start_left, upstream_start, separate_frames, frames_text, _pending_model_input, _helical_hetero
from .jobinputs_join import joinable, plan_join


# ------------------------------------------------------------------------------------------------ cards
def card(project: Project, job: Job, summ: dict, kind: str, reg=None, cls: int = 0, updated: float = 0.0) -> dict:
    """One candidate of an input chooser: what the job is and holds (particles: count, box / pixel size, poses and
    from which job, resolution; maps: resolution, box, pixel size, symmetry, particles, mask, classes)."""
    reg = reg or _reg()
    h = holds(project, job, reg)
    d = dict(id=job.id, name=job.name, type=job.type, label=job.label, status=job.status, updated=updated,
             holds=sorted(h), ref=str(job.id) + (f":{cls}" if cls else ""), cls=cls)
    res = resolution(summ, cls)
    d["resolution_a"] = round(res, 2) if res else None
    box, apix = _geometry(project, job, summ, reg)
    d.update(box=box, apix=round(apix, 4) if apix else None, sym=summ.get("sym"))
    n = summ.get("particles")
    if cls:
        row = next((c for c in class_table(summ) if int(c.get("cls", -1)) == int(cls)), {})
        n = row.get("particles", n)
        d["share"] = row.get("share")
    d["particles"] = n if isinstance(n, (int, float)) else None
    cp = _copies(project, job, summ)
    if cp:                                      # symmetry copies: N copies of M particles, the group, from which job
        d["copies"] = cp
        d["particles"] = cp["particles"]
    if job.type == "Select" and job.params.get("classes"):    # which side of the user's selection these particles are
        d["selection"] = "rejected" if job.params.get("rejected_of") else "selected"
        if job.params.get("rejected_of"):
            d["rejected_by"] = int(job.params["rejected_of"])
    if job.type in ("Class2D", "Select") and job.status == "finished" and "map" not in h:
        src = job
        if job.type == "Select":
            try:
                src = project.job(job.params["source"])
            except (KeyError, ValueError):
                src = None
        d["class_preview"] = src is not None and src.type == "Class2D"     # /api/project/classpreview
    if job.type == "Extract" and job.params.get("picks"):     # centred on the picks, or on aligned centres (dx, dy)
        rc = job.params.get("recenter")
        try:
            d["recentred"] = project.job(rc).name if rc else None
        except (ValueError, KeyError):
            d["recentred"] = f"job {int(rc):03d}"
    if kind in ("particles", "poses") and job.type in TOMO_POSE_JOBS:     # its own poses, the particles it used
        u = _tomo_used(project, job)
        if u is not None:
            d["particles"] = u
        qr = resolution(summ, 0)
        d["poses"] = dict(id=job.id, name=job.name, type=job.type, resolution_a=round(qr, 2) if qr else None)
    elif kind in ("particles", "poses"):
        try:
            q, path, _ = poses_lineage(project, job, reg)
        except (ValueError, KeyError):
            q, path = None, []
        if q is not None:
            qs = summ if q.id == job.id else project.summary_of(q)
            qr = resolution(qs, cls if q.id == job.id else 0)
            d["poses"] = dict(id=q.id, name=q.name, type=q.type, resolution_a=round(qr, 2) if qr else None)
            if path:                                # found upstream: "3D poses from TemplateMatch 088 via Class2D 092"
                d["poses"].update(upstream=True, via=poses_via_text(path).strip())
        else:
            d["poses"] = None
    if "map" in h:
        d["map"] = job.status == "finished"        # (the snapshot says which file, and whether a mask is there)
        if has_classes(job) and not cls:
            d["classes"] = [dict(cls=int(c["cls"]), particles=c.get("particles"), share=c.get("share"),
                                 resolution_a=_f(c.get("resolution_solvent_mask_a") or c.get("resolution_a")))
                            for c in class_table(summ)]
    from .clearing import info, kinds_text, state     # its heavy files cleared to free space (Disk space page)
    if state(job):
        c = info(job)
        d["cleared"] = dict(state=state(job), bytes=c.get("bytes", 0), what=kinds_text(c.get("kinds")))
    d["text"] = card_text(d)
    return d


def _copies(project: Project, job: Job, summ: dict) -> dict | None:
    """A job whose rows are symmetry copies of its particles: {rows, particles, sym, of (the job expanded)}, else
    None. A SymExpand job; a refinement / classification of one (its summary's particles > images)."""
    if job.type == "SymExpand":
        if not summ.get("rows"):
            return None
        of = summ.get("poses")
        if not of and job.params.get("poses") not in (None, "", 0):
            try:
                of = project.job(job.params["poses"]).name
            except (ValueError, KeyError):
                of = None
        return dict(rows=int(summ["rows"]), particles=int(summ.get("particles") or 0) or None, sym=summ.get("sym"),
                    of=of)
    n, im = summ.get("particles"), summ.get("images")
    if job.type == "Subtract" and summ.get("reverted") and (summ.get("copies") or 1) > 1:   # copies of one image
        return dict(rows=int(summ.get("rows") or 0), particles=n if isinstance(n, int) else None,
                    sym=summ.get("sym_expand"), of=summ.get("poses"))
    if job.type == "Subtract" and (summ.get("copies") or 1) > 1 and isinstance(im, int):   # one image per copy
        of = job.params.get("poses")
        try:
            of = project.job(of).name if of not in (None, "", 0) else None
        except (ValueError, KeyError):
            of = None
        return dict(rows=im, particles=n if isinstance(n, int) else None, sym=summ.get("sym_expand"), of=of)
    if isinstance(n, int) and isinstance(im, int) and 0 < im < n:
        q = job.params.get("poses")
        try:
            qj = project.job(q) if q not in (None, "", 0) else None
        except (ValueError, KeyError):
            qj = None
        sym = project.summary_of(qj).get("sym") if qj is not None and qj.type == "SymExpand" else None
        return dict(rows=n, particles=im, sym=sym, of=qj.name if qj is not None else None)
    return None


def best_class(summ: dict) -> int:
    """The class to go on with: the best resolution among classes with >= 10 % of the particles (else the largest)."""
    tab = class_table(summ)
    if not tab:
        return 0
    n = sum(c.get("particles") or 0 for c in tab) or 1
    big = [c for c in tab if (c.get("particles") or 0) >= 0.1 * n] or tab
    key = lambda c: (_f(c.get("resolution_solvent_mask_a") or c.get("resolution_a")) or 99.0, -(c.get("particles") or 0))
    return int(min(big, key=key)["cls"])


def card_text(d: dict) -> str:
    """One plain line: "41,000 particles · poses from Refine3D 051 (2.88 Å)"."""
    parts = []
    if d.get("cleared"):
        c = d["cleared"]
        parts.append(f"its {c['what']} were cleared - run it again first" if c["state"] == "cleared"
                     else f"its {c['what']} are being made again")
    if d.get("copies"):
        c = d["copies"]
        parts.append(f"{int(c['rows']):,} symmetry copies" + (f" ({c['sym']})" if c.get("sym") else "")
                     + (f" of {int(c['particles']):,} particles" if c.get("particles") else "")
                     + (f", from {c['of']}" if c.get("of") else ""))
    elif d.get("particles"):
        parts.append(f"{int(d['particles']):,} particles")
    if "recentred" in d:
        parts.append(f"re-centred on {d['recentred'][:3]} (aligned shifts)" if d["recentred"] else "at the picks")
    if "poses" in d:
        p = d["poses"]
        if p is None:
            parts.append("no 3D poses")
        elif p["id"] == d.get("id"):
            parts.append("with its poses")
        else:
            parts.append(("3D poses" if p.get("upstream") else "poses") + f" from {p['type']} {p['id']:03d}"
                         + (f" ({_ang(p['resolution_a'])})" if p.get("resolution_a") else "")
                         + (f" {p['via']}" if p.get("via") else ""))
    return " · ".join(parts)


def candidates(project: Project, job_type: str, input_name: str, summaries: dict | None = None,
               exclude: tuple = ()) -> list[dict]:
    """The jobs an input of a job type can take, newest first, as cards (classes of a multi-class job inside its
    card). summaries: {job id: summary} (the dashboard's cache), else read."""
    with one_registry():                          # (the frame checks per job asked the registry again each time)
        return _candidates(project, job_type, input_name, summaries, exclude)


def _candidates(project, job_type, input_name, summaries, exclude):
    reg = _reg()
    sp = reg.get(job_type)
    if sp is None:
        raise ValueError(f"unknown job type {job_type!r}")
    inp = next((i for i in sp.inputs if i.name == input_name), None)
    if inp is None:
        raise ValueError(f"{job_type} has no input {input_name!r}")
    project = Cached(project, summaries)
    out = []
    from .scheduler import input_status
    statuses = input_status(project, project.rows)
    for r in project.rows.itertuples():
        if r.type not in inp.types or int(r.id) in exclude or statuses[int(r.id)] not in (
                "finished", "queued", "running", "waiting", "suspended"):
            continue
        j = project.job(int(r.id))
        s = project.summary_of(j)
        if (inp.kind in ("particles", "poses") or inp.any_particles) and _empty(project, j):
            continue
        if input_refusal(project, sp, inp, j, reg):     # make's rule (apply): what is listed can be made
            continue
        try:
            c = card(project, j, s, inp.kind, reg, updated=float(r.updated))
        except Exception as e:                      # noqa: BLE001 - one odd job must not hide the others
            c = dict(id=j.id, name=j.name, type=j.type, label=j.label, status=j.status, ref=str(j.id), cls=0,
                     text=f"({e})")
        if statuses[j.id] == "suspended":
            c["status"] = "suspended"
        if inp.kind in ("particles", "poses") and job_type not in KEEPS_CLASSES:
            M, im = separate_frames(project, j)     # independent models: one class, never the whole job (apply)
            if M:
                c["need_class"] = f"{job_type} cannot take the whole of {j.name}: " + frames_text(im, range(1, M + 1))
        out.append(c)
    return sorted(out, key=lambda c: -c["id"])


def inherited_poses_note(project: Project, job_type: str, inputs: dict, settings: dict | None = None) -> str:
    """ "3D poses from TemplateMatch 088 via Class2D 092" when a job of this type made from these inputs would take
    3D poses found upstream of its particles (poses_lineage; jobinputs.apply's rule: its poses input left empty, a
    type it takes, no other reference map given), else "". The Jobs graph says it when a draft is wired."""
    reg = _reg()
    sp = reg.get(job_type)
    poses_in = next((i for i in sp.inputs if i.kind == "poses"), None) if sp is not None else None
    if poses_in is None or (inputs or {}).get(poses_in.name) not in (None, "", 0):
        return ""
    for i in sp.inputs:
        v = (inputs or {}).get(i.name)
        if i.kind != "particles" or i.many or v in (None, "", 0) or len(join_list(v) or ()) > 1:
            continue
        try:
            j = project.job(parse_ref((join_list(v) or [v])[0])[0])
            q, path, _ = poses_lineage(project, j, reg)
        except (ValueError, KeyError, TypeError):
            continue
        if q is not None and path and q.type in poses_in.types:
            q = upstream_start(project, sp, j, q, inputs or {}, reg, settings)
            if q is not None:
                path = next((p_ for c_, p_ in poses_candidates(project, j, reg)[0] if c_.id == q.id), path)
                return f"3D poses from {q.type} {q.id:03d}{poses_via_text(path)}"
    return ""


def resolve_text(project: Project, job_type: str, inputs: dict, settings: dict | None = None) -> dict:
    """What a form's particles inputs come to, one plain line each: {input: text} - e.g. particles = Refine3D 051:
    "41,000 particles · poses from Refine3D 051 (2.88 Å)"; particles = Extract 030 with poses = Refine3D 051: the
    particles of 030 that have poses in 051 counted. Several jobs for one input (plan_join): what their join comes
    to, and __join {input: {ok, error, particles, box, apix, poses, kind}} for the form's card."""
    reg = _reg()
    project = Cached(project)
    sp = reg.get(job_type)
    out = {}
    if sp is None:
        return out
    poses_in = next((i for i in sp.inputs if i.kind == "poses"), None)
    for i in sp.inputs:
        v = (inputs or {}).get(i.name)
        L = join_list(v) if not i.many and not i.setting else None
        if L is not None and len(L) > 1:
            if not joinable(sp, i):
                out[i.name] = f"{i.name} takes one job, not several"
                out.setdefault("__join", {})[i.name] = dict(ok=False, error=out[i.name])
                continue
            try:
                p = plan_join(project, sp, i, L, settings, reg)
            except (ValueError, KeyError) as e:
                msg = str(e.args[0]) if isinstance(e, KeyError) and e.args else str(e)
                out[i.name] = msg
                out.setdefault("__join", {})[i.name] = dict(ok=False, error=msg)
                continue
            out[i.name] = p["text"]
            q = p.get("poses")
            out.setdefault("__join", {})[i.name] = dict(
                ok=True, kind=p["kind"], particles=p.get("particles"), overlap=p.get("overlap"), box=p["box"],
                apix=p["apix"], poses=None if q is None else dict(id=q.id, name=q.name, type=q.type),
                poses_why=p.get("poses_why", ""), classes=p.get("classes"),
                class2d=p["class2d"].id if p.get("class2d") is not None else None)
            # class settings name classes of one job: a join has none of its own (the form hides and clears them)
            if i.kind == "particles":
                out["__pose_classes"] = False
            continue
        if L is not None:
            v = L[0] if L else None
        if i.kind != "particles" or v in (None, "", 0):
            continue
        try:
            r = resolve_particles(project, v, reg)
        except (ValueError, KeyError) as e:
            out[i.name] = str(e)
            continue
        q, via, up = r["poses"], "", False
        if q is not None and q.id != r["job"].id:   # found upstream (poses_lineage): a default only where this job
            try:                                    # takes such poses and no other reference map starts it (apply)
                path = poses_lineage(project, r["job"], reg)[1]
            except (ValueError, KeyError):
                path = []
            if path and (poses_in is None or q.type not in poses_in.types):
                q = None
            elif path:
                q = upstream_start(project, sp, r["job"], q, inputs or {}, reg, settings)
                if q is not None:
                    path = next((p_ for c_, p_ in poses_candidates(project, r["job"], reg)[0] if c_.id == q.id), path)
                    via, up = poses_via_text(path), True
        if poses_in is not None and (inputs or {}).get(poses_in.name) not in (None, "", 0):
            q, via, up = project.job(parse_ref(inputs[poses_in.name])[0]), "", False
        if "poses" in i.require:
            b = refinement_behind(project, r["job"], reg) if r["job"].type in i.also else None
            q = b[0] if b else r["job"]
        n = count(project, r["images"], q, r["classes"])
        if r["job"].type in TOMO_POSE_JOBS:         # (its own poses: the particles it used)
            q, n = r["job"], _tomo_used(project, r["job"])
        parts = [f"{n:,} particles" if n is not None else "particles"]
        if up and q is not None and n is not None:   # poses found upstream that do not cover every particle: said
            total = count(project, r["images"], None)
            if total is not None and n < total:
                parts[0] = f"{n:,} of {total:,} particles have poses in {q.type} {q.id:03d} (the others are left out)"
        if q is not None and not r["classes"] and ab_drew(project, q):    # an InitialModel's random draw
            dr = drawn_from(project, q, reg)
            whole = r["job"].id == q.id or (dr is not None and r["images"].id == dr.id)
            du = drawn_uids(project, q, reg) if whole else None
            if du is not None and "search_new" in _fields(sp) and n is not None and len(du) > n:
                parts[0] = (f"{len(du):,} particles ({n:,} with poses in {q.name}, the rest search all orientations "
                            f"first: Particles without poses search)")
                out["__search_new"] = True
            elif du is not None and n is not None and len(du) > n:
                parts[0] = (f"{n:,} particles: those {q.name} drew at random from {len(du):,} (max_particles); to "
                            f"use all of them, refine it with Refine3D first and take that job")
        if q is not None and not r["classes"] and q.status != "finished" and "search_new" in _fields(sp) \
                and not _helical_hetero(sp, settings or {}) and _pending_model_input(project, q, r["images"], reg):
            # an InitialModel from particles still to run, on a job still to run: which particles it is given is known
            # only then; the form ticks search_new as jobinputs.apply does for a job made without it (the run limits
            # the particles without a pose to that input: model_input_scope)
            c = project.job(q.params["class2d"])
            parts[0] = (f"the particles of {c.name} once {q.name} has run (those it did not use search all "
                        f"orientations first: Particles without poses search)")
            out["__search_new"] = True
        if r["images"].id != r["job"].id:
            parts.append(f"images of {r['images'].type} {r['images'].id:03d}")
        if q is None:
            parts.append("no 3D poses" + (" (searched from the reference map)" if job_type == "Refine3D" else ""))
        else:
            qr = resolution(project.summary_of(q), r["classes"][0] if r["classes"] and q.id == r["job"].id else 0)
            parts.append(("3D poses" if up else "poses") + f" from {q.type} {q.id:03d}"
                         + (f" ({_ang(qr)})" if qr else "") + via)
        if r["classes"]:
            parts.append(f"class {r['classes'][0]}")
        out[i.name] = " · ".join(parts)
        # the form's "Use only classes" means something only when the poses come from a job with classes: the
        # form hides (and clears) it otherwise (inputs.js note)
        out["__pose_classes"] = bool(q is not None and has_classes(q))
    return out


TOMO_POSE_JOBS = ("TomoRefine3D", "TomoReconstructParticle")   # tilt-stack particles with their own 3D poses


def _tomo_used(project: Project, job: Job) -> int | None:
    """The particles a subtomogram pose job used (its poses table, used rows); None when unreadable."""
    try:
        q = project.table(job, "poses").read(["used"])
    except (OSError, ValueError, KeyError):
        return None
    return int(np.asarray(q["used"], bool).sum()) if "used" in q else None


def count(project: Project, images: Job, poses: Job | None, classes: tuple = ()) -> int | None:
    """Particles of an images job that have poses in a poses job (of these classes); without poses all of them."""
    a = _uids(project, images)
    if poses is None:
        return None if a is None else len(a)
    b = _uids(project, poses, classes)
    if a is None or b is None:
        return None if b is None else len(b)
    return int(np.isin(a, b, assume_unique=True).sum())


# ------------------------------------------------------------------------------------------------ prefill
def family(project: Project, job: Job, reg=None) -> int | None:
    """The particle family of a job: the picks its particles were extracted from (any extraction of the same picks
    shares the particle uids), else its first image job."""
    reg = reg or _reg()
    try:
        im = images_of(project, job, reg)
    except (ValueError, KeyError):
        return None
    seen = set()
    while im is not None and im.id not in seen:
        seen.add(im.id)
        if im.params.get("picks") not in (None, "", 0):          # 0: an imported Extract, no Pick job
            return int(im.params["picks"])
        nxt = im.params.get("source") if im.type in ("Select", "ParticleSets") else im.params.get("particles")
        if nxt in (None, ""):
            return im.id
        im = images_of(project, project.job(nxt), reg)
    return im.id if im is not None else None


TIERS = (("Refine3D", "LocalRefine", "HeteroRefine", "Class3D", "ModeMaps"), ("InitialModel",))   # newest first in
# the first tier that has one: an ab initio run made after the refinements is not "the newest alignments"; SymExpand /
# Subtract / ImportParticles are taken only when chosen


def recentred_on(project: Project, base: Job | None, a: Job | None, types=(), reg=None) -> Job | None:
    """The poses for an extraction re-centred on a 3D job: that job's, unless the newest alignment a is of these very
    particles (a 3D classification of the old extraction, made after it, was taken before)."""
    rc = base.params.get("recenter") if base is not None and base.type == "Extract" else None
    if rc in (None, "", 0):
        return a
    try:
        rj = project.job(int(rc))
        if rj.status == "finished" and (not types or rj.type in types) and (
                a is None or images_of(project, a, reg or _reg()).id != base.id):
            return rj
    except (KeyError, ValueError):
        pass
    return a


def newest_alignment(project: Project, from_job: Job | None = None, require: tuple = (), types: tuple = (),
                     reg=None) -> Job | None:
    """The newest finished refinement (then ab initio) job, of the same particle family as from_job if given."""
    reg = reg or _reg()
    fam = family(project, from_job, reg) if from_job is not None else None
    rows = project.jobs()
    rows = rows[rows["status"] == "finished"].sort_values("id", ascending=False)
    later = None
    for tier in TIERS:
        for r in rows[rows["type"].isin(tier)].itertuples():
            t = r.type
            if types and t not in types or not set(require) <= set(type_holds(t, reg)):
                continue
            j = project.job(int(r.id))
            if fam is not None and family(project, j, reg) != fam:
                continue
            if _special(project, j, reg):           # a refinement of subtracted / expanded particles: only if no other
                later = later or j
                continue
            return j
    return later


def _special(project: Project, j: Job, reg) -> bool:
    """A refinement of subtracted particles or of symmetry-expanded poses (focused work, not the consensus)."""
    try:
        im_ = images_of(project, j, reg)
        if im_.type in ("Subtract", "SubParticles") and not im_.params.get("revert"):
            return True
        q = j.params.get("poses")
        q = project.job(q) if q not in (None, "", 0) else None
        return q is not None and q.type in ("SymExpand", "Subtract", "SubParticles") and not q.params.get("revert")
    except (ValueError, KeyError):
        return False


def _job_no(v) -> int:
    """A job-naming parameter as its job number (a "12:1" class reference: 12), -1 when it names none."""
    try:
        return int(str(v).split(":")[0]) if v not in (None, "", 0) else -1
    except ValueError:
        return -1


def _copies_route(project: Project, j: Job):
    """The focus mask (job number) of the symmetry-expansion route a job is on - a LocalRefine of SymExpand copies, a
    focused Class3D of such copies, a Select of its classes, a CtfRefine of such a LocalRefine - or None. The route:
    LocalRefine of one subunit in a mask -> focused Class3D (no alignment) -> Select the good classes (their copies,
    jobs.selected_copies) -> LocalRefine -> ... -> LocalRefine with High resolution."""
    try:
        if project.ancestor(j, ("SymExpand",)) is None:
            return None
        for _ in range(8):
            if j.type == "LocalRefine":
                m = j.params.get("mask")
                return int(m) if m not in (None, "", 0) else None
            if j.type == "Class3D":
                m = str(j.params.get("mask") or "").strip()
                return int(m) if m.isdigit() else None
            nxt = j.params.get("source") if j.type == "Select" else j.params.get("refine") if j.type == "CtfRefine" \
                else None
            if nxt in (None, "", 0):
                return None
            j = project.job(nxt)
    except (ValueError, KeyError):
        return None
    return None


def _route_class3d(project, j, mk, add, what="these copies"):
    add("Class3D", {"particles": j.id}, f"focused 3D classes of {what} in mask {mk:03d}, without alignment: keep the "
        "classes of good copies (Select), refine them locally again; repeat while the map in the mask improves",
        settings=dict(mask=str(mk), sym="C1"), title="Class3D, focused on the copies")


def _route_expand(project, j):
    """The SymExpand job a route job's copies come from: each round's LocalRefine starts from its poses (the
    consensus's)."""
    try:
        return project.ancestor(j, ("SymExpand",))
    except (ValueError, KeyError):
        return None


def _group_order(g: str) -> int:
    """The number of operators of a point group Cn / Dn / T / O / I (I1 - I4); 0: none of these."""
    m = re.fullmatch(r"([CD])(\d+)", g)
    if m:
        return int(m.group(2)) * (1 if m.group(1) == "C" else 2)
    return {"T": 12, "O": 24}.get(g, 60 if re.fullmatch(r"I[1-4]?", g) else 0)


def _route_sites(project, j, s, add, applied_sym):
    """A partner at one of the n symmetric sites (wiki symmetry-relaxation "One partner per particle near the axis"),
    for Cn / Dn (n classes; not for T / O / I): after the classification of symmetry copies whose classes drained into
    one - the particles classified over all sites instead; after a classification of whole particles at a symmetric
    refinement's poses, in a focus mask, without symmetry, with two or more populated classes - the classes made one
    map, each turned onto the largest class's site (Reconstruct align_classes)."""
    try:
        tab = class_table(s)
        sizes = [c.get("particles") or 0 for c in tab]
        n = sum(sizes)
        e_ = _route_expand(project, j)
        if e_ is not None:                          # symmetry copies (any focus mask: a job's or an .mrc)
            g = str(e_.params.get("sym") or "").strip().upper()     # (the expansion's group: imported C1 poses too)
            src = e_.params.get("poses")
            if not n or max(sizes) < 0.9 * n or len(tab) < 2 or src in (None, "", 0) or g[:1] not in ("C", "D") \
                    or _group_order(g) < 2:
                return
            k = _group_order(g)
            add("Class3D", {"particles": project.job(src).id}, f"the copies' classes drained into one "
                f"({100 * max(sizes) / n:.0f} %): for a partner at one of the {g} sites, classify the particles, not "
                f"their copies, in a mask over all {k} sites with {k} classes, then make one map of them (Reconstruct "
                "with align_classes)", settings=dict(n_classes=k, sym="C1"), title="Class3D, a partner at one of the "
                "sites", warn=True)
            return
        mk = str(j.params.get("mask") or "").strip()
        if not mk or mk.lower() in ("auto", "static", "none") or str(j.params.get("sym_expand") or "").strip() \
                or applied_sym(project, j) != "C1" or sum(1 for x in sizes if x > 0) < 2:
            return
        pq = j.params.get("poses")
        q = project.job(pq) if pq not in (None, "", 0) else poses_of(project, project.job(j.params["particles"]))
        g = applied_sym(project, q) if q is not None else "C1"
        if g[:1] not in ("C", "D") or _group_order(g) < 2:
            return
        add("Reconstruct", {"particles": images_of(project, j).id, "poses": j.id},
            f"one map of every class, each class's poses turned by the {g} operator that brings its map onto the "
            f"largest class's: a partner at one of the {g} sites, classified in a mask over all of them, at one "
            "site", settings=dict(align_classes=g, sym="C1"), title="Reconstruct, classes turned onto one site",
            lift=True)                              # (the classes' result asks for it: first in the page's menu)
    except (ValueError, KeyError, TypeError):
        return


def _route_final(project, j, mk, add, why):
    try:
        from .jobpresets import get as preset_get
        hr = dict(preset_get("LocalRefine", "High resolution", project).get("values") or {})
    except (KeyError, ValueError):
        hr = {}
    e_ = _route_expand(project, j)
    add("LocalRefine", {"particles": j.id, **({"poses": e_.id} if e_ is not None else {}), "mask": mk}, why,
        settings=dict(hr, sym="C1"), title="LocalRefine, High resolution")


# job types that do not use 3D poses: prefill keeps their particles as given (a 2D classification of a selection is of
# that selection, not of the newest ab initio / refinement subset of it)
POSELESS = ("Class2D",)


def newest_images(project: Project, types, reg: dict) -> int | None:
    """The newest finished job among types that holds particle images (an extraction, a selection, Polish, CtfRefine,
    a join), never the rejected half of a 2D selection (its `rejected_of`): Class2D's default particles - its form
    opened on "Choose one." beside finished extractions and selections."""
    rows = project.rows if hasattr(project, "rows") else project.jobs()
    ok = rows[(rows["status"] == "finished") & rows["type"].isin([t for t in types if "images" in type_holds(t, reg)])]
    for jid in sorted((int(x) for x in ok["id"]), reverse=True):
        try:
            if not project.job(jid).params.get("rejected_of"):
                return jid
        except KeyError:
            continue
    return None


def prefill(project: Project, job_type: str, given: dict | None = None, from_ref=None) -> dict:
    """A New job form's inputs filled in, particles with poses wherever they exist: the job the user came from
    (from_ref) when it holds poses; else the newest finished refinement of the same particles (the same picks) -
    that refinement itself when it refined these particles or a subset of them, else these particles with its poses
    as the poses input (e.g. a re-extraction). Returns dict(inputs, notes: one plain line per particles input)."""
    reg = _reg()
    project = Cached(project)
    sp = reg.get(job_type)
    if sp is None:
        return dict(inputs=dict(given or {}), notes={})
    ins = {k: v for k, v in (given or {}).items() if v not in (None, "")}
    poses_in = next((i for i in sp.inputs if i.kind == "poses"), None)
    src = None
    if from_ref not in (None, "", 0):
        try:
            src = project.job(parse_ref(from_ref)[0])
        except KeyError:
            src = None
    for i in sp.inputs:                             # a tilt series (TomoReconstruct): the job the user came from,
        if i.kind == "tilts" and ins.get(i.name) in (None, "", 0):  # else the newest FINISHED one (a queued / running
            if src is not None and src.type in i.types:              # TomoCtfRefine / TomoPolish is never a default)
                ins[i.name] = src.id
            else:
                rows = project.rows if hasattr(project, "rows") else project.jobs()
                ok = rows[(rows["status"] == "finished") & rows["type"].isin(i.types)]
                if len(ok):
                    ins[i.name] = int(ok["id"].max())
    for i in sp.inputs:                             # a required map (Sharpen's refinement, DensityModify's maps):
        if i.kind == "map" and not i.many and not i.optional and ins.get(i.name) in (None, "", 0):
            if src is not None and src.type in i.types:      # the job the user came from, else the newest one
                ins[i.name] = src.id                         # (the form showed "Choose one." with nothing chosen)
            else:
                rows = project.rows if hasattr(project, "rows") else project.jobs()
                ok = rows[(rows["status"] == "finished") & rows["type"].isin(i.types)]
                if len(ok):
                    ins[i.name] = int(ok["id"].max())
    for i in sp.inputs:
        if i.kind != "particles" or i.many:
            continue
        cur = ins.get(i.name)
        if len(join_list(cur) or ()) > 1:            # several jobs, joined: as given (no poses of a refinement added)
            continue
        if cur in (None, "", 0) and src is not None and src.type in i.types:
            cur = ins[i.name] = src.id
        if cur in (None, "", 0) and (i.optional or poses_in is not None and ins.get(poses_in.name) not in (None, "", 0)):
            continue                                # optional (ModelMap's grid from particles, SymExpand's images:
            #   empty = the default), or poses already chosen: particles from another alignment would contradict them
        if job_type in POSELESS:                    # (no poses to match: the newest particle images, as the form's
            if cur in (None, "", 0) and not i.optional:    # cards list them; Refine3D's came from the alignment below)
                imgs = newest_images(project, i.types, reg)
                if imgs is not None:
                    ins[i.name] = imgs
            continue
        base = None
        if cur not in (None, "", 0):
            try:
                base = project.job(parse_ref(cur)[0])
            except KeyError:
                continue
            from .tomo_class2d import TOMO_PARTICLE_JOBS
            if base.type in TOMO_PARTICLE_JOBS:     # tilt-stack particles: their own poses (or none), never another
                continue                            # job's single-particle alignment
            if "poses" in holds(project, base, reg) or poses_in is not None and ins.get(poses_in.name) \
                    or _own_poses(project, base, reg) is not None:
                continue                            # it brings its own poses (or the user chose them); poses found
                # upstream of it (poses_lineage) are the default only when no newer alignment of the family is
        from .jobspec import input_classes
        a = recentred_on(project, base, newest_alignment(project, base, require=i.require, types=tuple(i.types),
                                                         reg=reg), poses_in.types if poses_in else i.types, reg)
        aref = a.id if a is not None else None
        if a is not None and has_classes(a):        # a classification: its best class, where one class can be taken
            best = best_class(project.summary_of(a))
            if input_classes(sp, i) and best:
                aref = f"{a.id}:{best}"
            else:
                a = newest_alignment(project, base, require=i.require, reg=reg,
                                     types=tuple(x for x in i.types if "classes" not in type_holds(x, reg)))
                aref = a.id if a is not None else None
        if a is None:
            continue
        if base is None:
            ins[i.name] = aref
            continue
        try:
            ia, ib = images_of(project, a, reg), images_of(project, base, reg)
            same = ia.id == ib.id or ib.id in [project.job(n).id for n in project.lineage(ia)]
        except (ValueError, KeyError):
            same = False
        if same or poses_in is None or "poses" in i.require:
            ins[i.name] = aref                       # the refined particles (the same set, or a cleaned subset of it)
        elif a.type in poses_in.types:
            ins[poses_in.name] = a.id                # these particles (e.g. re-extracted), with those poses
    return dict(inputs=ins, notes=resolve_text(project, job_type, ins))
