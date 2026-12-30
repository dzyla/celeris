# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Clearing finished jobs to free disk space, and running them again (the Disk space page, web/space.js; storage_api.py;
api Project.clear / run_again, JobResult.clear / run_again; MCP clear_plan / clear_jobs / run_again / empty_trash).

A cleared job keeps everything other jobs need to know what it was and what came from it - job.json (settings,
inputs), summary.json (key numbers), figures, logs, tables (picks, particles, poses, classes as uid tables), statistics
(.json), models, star files, the class images in its job folder - and its catalog rows (micrographs / picks / chunks):
it stays in the job list, marked "cleared (N GB)". What goes is what makes the space (CLEAR_KINDS, storage.py's kinds):
micrographs (.mrc in a MotionCtf / TomoMotionCtf data folder), particle stacks (.mrcs in a data folder), maps (other
.mrc: maps, half maps, masks, tomograms, the live maps of a running 3D job), and the dashboard's caches (deleted
outright: made again when a page shows them).

The files are moved, never copied, into Trash/<job>_clearedK/<their path in the project> (a file on another file system
- a data folder linked to another disk - into .celeris_cleared/<tag>/ beside it, on its own disk), with
Trash/<tag>/cleared.json listing each one: Restore renames them back (exact, instant); Empty Trash (empty_trash) is the
permanent delete, and clear(delete=True) deletes at once. Refused (why_not): a job that is not finished; one a running /
queued / waiting job reads from (storage._busy_jobs: every input, transitively); a MotionCtf job whose micrographs a
CTF refit reads in place (ctfrefit.readers); imports (their files came from outside
and would not come back: NEVER, params imported); a Live session's job; a job or data folder linked into another
project; nothing heavy to clear; on a cluster node (Project.remote).

Run again (run_again) makes a cleared job's files again from its stored settings and inputs, in place - the same job
number, so the jobs made from it keep their inputs:
  EXACT (MotionCtf, Extract: project.REBUILDABLE)   queued as itself; the movie pipeline makes again every micrograph /
      stack whose file is missing (Project.done on a purged job) and replaces its catalog row. Particle uids are a hash
      of the movie and the pick position (docs/project-design.md "Particle identity"), so the same picks give the same
      uids: after the run the uid set (Extract) / the per-micrograph defocus (MotionCtf) is compared with the snapshot
      taken at the clear (data/jNNN_clear_snapshot.json) and the result kept in params rerun_after_clear.check.
  any other job type                                  a new run of the job as itself (Project.clear_run: what the clear
      kept goes to Trash/<job>_runK, then queued; the same settings and inputs). Not bit for bit: GPU summation order
      and thread timing are not fixed, so maps / poses / numbers agree to the noise (RERUN_NOTE); the key numbers
      before and after are kept in rerun_after_clear. Refused while a job made from it runs or is queued; with
      finished jobs made from it only when confirmed (they used the earlier run's results); never in place for a job
      with classes another job may have chosen (Class2D, Class3D, HeteroRefine, ...: class numbers can change) - such a
      job runs again as a new job (as_new) instead.
A job needing a cleared input's files (needs: the particle stacks of its particles input, the maps of its inputs, the
micrographs of its MotionCtf for a picking / extraction job) is refused at make (refuse_cleared_inputs), waits in the
queue while that input runs again, and fails with what to do when it does not (scheduler.next_job); the chain of
cleared inputs a job needs is queued in order by run_again(chain=True).
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shutil
import threading
import time
from contextlib import contextmanager

from . import flocks as fcntl
from . import pathmap
from . import storage as st

CLEAR_KINDS = ("micrographs", "particles", "maps")      # the heavy kinds a clear moves (caches: deleted, not flagged)
TRASH = "Trash"
SIBLING = st.CLEARED_SIBLING                            # .celeris_cleared: beside a file on another file system
MANIFEST = "cleared.json"
LOCK = ".clearing.lock"                                 # <root>/.clearing.lock: _locked
NEVER = ("Import", "ImportParticles", "ImportMicrographs", "ImportMap", "DownloadEMPIAR", "DownloadCZPortal", "TomoImport",
         "SimulateParticles")                     # (its stacks are what its ImportParticles job reads)
EXACT = ("MotionCtf", "Extract")                        # made again in place, bit for bit up to GPU order (= REBUILDABLE)
OWN_STACKS = ("Extract", "Polish", "Subtract", "SubParticles", "TomoExtract")   # jobs whose particle images are their
#                                                         own files (a Select / ParticleSets / CtfRefine on the fly
#                                                         reads another job's stacks)
TABLE_ONLY = ("Select", "ParticleSets", "RebalanceViews", "SymExpand", "ExportPicks", "Starred", "Curate",
              "BestMicrographs", "MicrographSubset", "ReviewPicks", "MergePicks", "FilamentPick", "ImportPicks")   # jobs that read their inputs' tables only
MIC_READERS = ("Pick", "DeepPick", "TemplateMatch", "FilamentNet", "Extract", "ManualPick", "Denoise",   # read micrographs
               "TomoAlign", "TomoReconstruct", "TomoExtract", "TomoCtfRefine", "TomoPolish")        # / tilt images
STACK_PARAMS = dict(CtfRefine="refine", Polish="refine", Sieve="refine", RefineChain="refine", AttributeGains="refine")   # an input other than
#                                                         particles / stacks whose job's particle images are read
KEEP_NAME = re.compile(r"gain_estimate")              # .mrc files that are no map: a MotionCtf's estimated gain
#                                                         (gainest.py; Polish of any job after it reads it) stays
CLASS_RERUN = ("Class2D",)                              # + project.has_classes: no rerun in place under their users
ACTIVE = st.ACTIVE
RERUN_NOTE = {
    "MotionCtf": "motion and CTF are computed again from the same movies and settings; deterministic up to the order "
                 "of GPU sums, checked after the run against the defocus each micrograph had before",
    "Extract": "the same picks give the same particle uids at the same positions, checked after the run against the "
               "uid set before; the images are cut again from the micrographs as they are now (a MotionCtf run again "
               "since, or a threshold changed on the Pick job since the extraction, shows here)",
}
DEFAULT_NOTE = ("a new run with the same settings and inputs: seeds are settings, but the order of GPU sums and thread "
                "timing are not fixed, so maps, poses and numbers agree to the noise, not bit for bit; the earlier "
                "run's tables and figures are kept in Trash/<job>_runK")


# ------------------------------------------------------------------------------------------------ what a job holds
def files_of(prj, j) -> tuple[list, list]:
    """(heavy, caches) of a job: [(absolute path, kind, bytes)], never through a link (a linked file or folder inside
    the job is not followed; the job / data folder itself may be a link to another disk). Heavy: .mrc anywhere in the
    job / data folder, .mrcs only in its data folder (a job folder's .mrcs are class images: kept)."""
    heavy, caches = [], []
    for top, in_data in ((j.path, False), (j.data_path, True)):
        if not os.path.isdir(top):
            continue
        for dp, dns, fs in os.walk(top):
            rel = os.path.relpath(dp, top)
            parts = () if rel == "." else tuple(rel.split(os.sep))
            dns[:] = [d for d in dns if not os.path.islink(os.path.join(dp, d)) and d not in (SIBLING, st._SIBLING)]
            #        (.celeris_purged: micrographs a Best micrographs purge set aside on that disk - its own record)
            for f in fs:
                p = os.path.join(dp, f)
                if KEEP_NAME.search(f):
                    continue
                try:
                    if os.path.islink(p):
                        continue
                    sz = os.lstat(p).st_size
                except OSError:
                    continue
                k = st._kind(parts, f, j.type, in_data)
                if k == "caches":
                    caches.append((p, k, sz))
                elif k in CLEAR_KINDS and not (k == "particles" and not in_data):
                    heavy.append((p, k, sz))
    return heavy, caches


def info(j) -> dict:
    """A job's clear record (params cleared, or the one a run again is making good), {} when none."""
    c = (j.params or {}).get("cleared")
    if c:
        return c
    r = (j.params or {}).get("rerun_after_clear") or {}
    return r.get("cleared") or {} if r and not r.get("done") else {}


def state(j) -> str | None:
    """'cleared' (its heavy files are gone), 'rerunning' (queued / running to make them again), None (whole)."""
    c = (j.params or {}).get("cleared")
    r = (j.params or {}).get("rerun_after_clear") or {}
    pending = bool(c) or bool(r and not r.get("done"))
    if not pending:
        return None
    return "rerunning" if j.status in ACTIVE else "cleared"


def kinds_text(kinds: dict) -> str:
    names = dict(micrographs="micrographs", particles="particle stacks", maps="maps")
    return ", ".join(names.get(k, k) for k, v in (kinds or {}).items() if v) or "files"


def _gb(b) -> str:
    return f"{(b or 0) / 1e9:.2f} GB"


def _rows_busy(prj):
    rows = prj.jobs()
    return rows, st._busy_jobs(rows), st._imported_jobs(rows)


def linked_into(prj, rows) -> dict:
    """{job id: [ImportMap job names]}: ImportMap jobs (link on) whose files are links to this project's job files -
    a clear of such a job would leave their links empty (and a job reading the ImportMap is not this job's user)."""
    by_name = {r.name: int(r.id) for r in rows.itertuples()}
    root = os.path.abspath(prj.root)
    out: dict = {}
    for r in rows.itertuples():
        if r.type != "ImportMap" or r.status == "deleted":
            continue
        try:
            p = json.loads(r.params) if isinstance(r.params, str) else (r.params or {})
        except ValueError:
            continue
        if not p.get("link"):
            continue
        for k in ("path", "half1", "half2", "mask"):
            v = p.get(k)
            if not v:
                continue
            try:
                rel = os.path.relpath(os.path.abspath(prj.abs(v)), root).split(os.sep)
            except ValueError:                           # (on another Windows drive: not this project's)
                continue
            i = None
            if len(rel) > 2 and rel[0] == "jobs":
                i = by_name.get(rel[1])
            elif len(rel) > 2 and rel[0] == "data" and rel[1].isdigit():
                i = int(rel[1])
            if i is not None and i != int(r.id) and r.name not in out.get(i, []):
                out.setdefault(i, []).append(r.name)
    return out


def why_not(prj, j, busy: set | None = None, imported: set | None = None, heavy: int | None = None,
            linked: dict | None = None, refits: dict | None = None) -> str:
    """Why this job cannot be cleared ('' when it can). refits: ctfrefit.readers (CTF refits reading a MotionCtf
    job's micrographs in place; read here when not given)."""
    if getattr(prj, "remote", False):
        return "refused on a cluster node: clear from the dashboard's machine"
    if j.type in NEVER or (imported is not None and j.id in imported) or (j.params or {}).get("imported"):
        return "imported: its files came from outside and would not come back"
    if state(j) == "cleared":
        return "cleared already"
    if j.status in ACTIVE:
        return f"{j.status}: clear it when it has finished"
    if j.status != "finished":
        return "only finished jobs are cleared (a failed or stopped one is moved to Trash instead)"
    if (j.params or {}).get("live"):
        return "a Live session's job (its session may take it up again)"
    if busy is not None and j.id in busy:
        return "a running or queued job reads it (or a job after it): clear it when that has ended"
    if j.type == "MotionCtf":                          # CTF refits read its micrographs where they are
        from .ctfrefit import read_by
        if why := read_by(prj, j, "cleared", refits):
            return why
    if linked and linked.get(j.id):
        return (f"{', '.join(linked[j.id])} link{'s' if len(linked[j.id]) == 1 else ''} to its files (Import a map, "
                "link on): their maps would be gone")
    for p in (j.path, j.data_path):
        o = st.other_project(p, prj.root)
        if o:
            return f"its {'data' if p == j.data_path else 'job'} folder is in another project ({o}): not touched"
        if why := st.link_refusal(prj, p):             # (a link copied from another project: storage.py)
            return f"{why}: not touched"
    if heavy is not None and heavy <= 0:
        return "nothing heavy to clear (no micrographs, stacks or maps)"
    return ""


def rerun_kind(prj, j, users: list | None = None) -> str:
    """How a cleared job runs again: exact (in place, checked), new (in place, a new run), as_new (a new job: its
    classes may have been chosen by the jobs after it), none."""
    from .project import has_classes
    if j.type in NEVER:
        return "none"
    if j.type in EXACT:
        return "exact"
    users = prj.dependents(j) if users is None else users
    if users and (j.type in CLASS_RERUN or has_classes(j)):
        return "as_new"
    return "new"


# ------------------------------------------------------------------------------------------------ what needs what
def stack_owner(prj, j):
    """The job whose stack files a particle job's images are read from (an Extract, Polish, Subtract, SubParticles,
    TomoExtract, or a CtfRefine with corrected stacks), or None: along the particles route (jobinputs.images_of), a
    Select / ParticleSets to its source, a CtfRefine on the fly to its particles."""
    from .jobinputs import images_of
    seen = set()
    while j is not None and j.id not in seen:
        seen.add(j.id)
        if (j.type in OWN_STACKS and not (j.type == "Subtract" and (j.params or {}).get("revert"))) \
                or (j.type == "CtfRefine" and (j.params or {}).get("optics_images") == "stacks"):
            return j                            # (a Subtract that reverted to the original particles: its source's)
        try:
            k = images_of(prj, j)
        except (ValueError, KeyError, TypeError):      # (tomography: no particles setting - its stacks one below)
            k = j
        if k.id != j.id:
            j = k
            continue
        p = j.params or {}
        j = _job_or_none(prj, p.get("source") or p.get("particles") or p.get("stacks"))
    return None


def _particles_key(jtype: str) -> str:
    try:
        from .jobinputs import PARTICLES_FROM, _reg
        sp = _reg().get(jtype)
        k = getattr(sp, "particles_from", None) if sp is not None else None
        return k or PARTICLES_FROM.get(jtype, "particles")
    except Exception:                                  # noqa: BLE001 - a registry that does not load: the usual name
        return "particles"


def _job_or_none(prj, ref):
    from .jobinputs import parse_ref
    if ref in (None, "", 0, "0", "none"):
        return None
    try:
        return prj.job(parse_ref(ref)[0])
    except (KeyError, ValueError, TypeError):
        return None


def needs(prj, jtype: str, params: dict, input_ids, cleared_ids: set | None = None) -> list[dict]:
    """The cleared (or running-again) jobs whose removed files a job of this type with these inputs reads:
    [{id, name, type, what, state, bytes}]. cleared_ids: the jobs that carry a clear mark (a pre-filter)."""
    out: dict = {}

    def add(d, what):
        s = state(d)
        if s is None or (cleared_ids is not None and d.id not in cleared_ids):
            return
        c = info(d)
        if not (c.get("kinds") or {}).get(what):
            return
        out.setdefault(d.id, dict(id=d.id, name=d.name, type=d.type, what=[], state=s, bytes=int(c.get("bytes") or 0)))
        if what not in out[d.id]["what"]:
            out[d.id]["what"].append(what)

    ins = [k for k in (_job_or_none(prj, i) for i in (input_ids or [])) if k is not None]
    params = params or {}
    if jtype not in TABLE_ONLY or (jtype == "ParticleSets" and params.get("stacks") == "write"):
        if jtype not in TABLE_ONLY:
            for d in ins:
                add(d, "maps")
        ref = (params.get(_particles_key(jtype)) or params.get("particles")    # (tomography's stacks; a CtfRefine's
               or params.get("stacks") or params.get(STACK_PARAMS.get(jtype, "")))     # refinement; a join's list)
        for r in (ref if isinstance(ref, (list, tuple)) else [ref]):
            p = _job_or_none(prj, r)
            o = stack_owner(prj, p) if p is not None else None
            if o is not None:
                add(o, "particles")
    if jtype == "ParticleSets" and params.get("stacks") != "write" and isinstance(params.get("particles"), list):
        owners = {o.id: o for r in params["particles"] if (q := _job_or_none(prj, r)) is not None
                  and (o := stack_owner(prj, q)) is not None}           # several extractions joined: written too
        if len(owners) > 1:
            for o in owners.values():
                add(o, "particles")
    if jtype in MIC_READERS or (jtype == "SubParticles" and params.get("source", "auto") != "particles"):
        for d in ins:
            m = prj.ancestor(d, ("MotionCtf", "TomoMotionCtf"))
            if m is not None:
                add(m, "micrographs")
    for v in out.values():
        v["what_text"] = kinds_text({k: 1 for k in v["what"]})
    return list(out.values())


def job_needs(prj, j, cleared_ids: set | None = None) -> list[dict]:
    return needs(prj, j.type, j.params or {}, j.inputs, cleared_ids)


def marked_ids(rows) -> set:
    """Jobs whose params carry a clear mark (cleared, or a run again not done): a text test on the catalog rows."""
    return {int(i) for i, p in zip(rows["id"], rows["params"])
            if isinstance(p, str) and ('"cleared"' in p or '"rerun_after_clear"' in p)}


def blocked_text(n: list[dict], who: str = "") -> str:
    parts = [f"{x['name']} ({x['what_text']}, {_gb(x['bytes'])})" for x in n]
    return (f"{who + ': ' if who else ''}input{'s' if len(n) > 1 else ''} cleared - {'; '.join(parts)} "
            f"{'were' if len(n) > 1 else 'was'} cleared to free disk space. Run {'them' if len(n) > 1 else 'it'} "
            "again first (Run again on its page, or Run the chain again on this job's page; Restore when it is "
            "still in the Trash)")


def refuse_cleared_inputs(prj, jtype: str, inputs: dict, input_ids) -> None:
    """jobs.new_job: a job whose inputs' files were cleared (and are not being made again) is not made."""
    try:
        rows = prj.jobs()
    except Exception:                                  # noqa: BLE001
        return
    marked = marked_ids(rows)
    if not marked:
        return
    ids = list(input_ids or [])
    from .jobinputs import parse_ref
    for v in (inputs or {}).values():
        for r in (v if isinstance(v, (list, tuple)) else [v]):
            try:
                ids.append(prj.job(parse_ref(r)[0]).id)
            except (KeyError, ValueError, TypeError):
                pass
    n = [x for x in needs(prj, jtype, inputs or {}, sorted(set(ids)), marked) if x["state"] == "cleared"]
    if n:
        raise ValueError(blocked_text(n, jtype))


# ------------------------------------------------------------------------------------------------ plan and clear
def plan(prj, jobs: list, examples: int = 40) -> dict:
    """A dry run: what clearing these jobs would move, per job and kind, and what is refused and why. files: the number
    to pass as clear's confirm."""
    rows, busy, imported = _rows_busy(prj)
    linked = linked_into(prj, rows)
    from .ctfrefit import readers
    refits = readers(prj)
    users = {}
    for r in rows.itertuples():
        for i in json.loads(r.inputs):
            users.setdefault(int(i), []).append(r.name)
    per, refused, ex = [], [], []
    tot_b = tot_n = cache_b = 0
    for ref in jobs:
        try:
            j = prj.job(ref)
        except (KeyError, ValueError):
            refused.append(dict(job=str(ref), why="no such job"))
            continue
        heavy, caches = files_of(prj, j)
        hb = sum(x[2] for x in heavy)
        why = why_not(prj, j, busy, imported, hb, linked, refits)
        if why:
            refused.append(dict(job=j.name, why=why))
            continue
        kinds = {k: sum(x[2] for x in heavy if x[1] == k) for k in CLEAR_KINDS}
        cb = sum(x[2] for x in caches)
        rk = rerun_kind(prj, j, users.get(j.id, []))
        mv = missing_movies(prj, j)
        per.append(dict(job=j.name, id=j.id, type=j.type, files=len(heavy), bytes=hb, kinds=kinds, caches=cb,
                        used_by=users.get(j.id, []), rerun="none" if mv else rk,
                        note=RERUN_NOTE.get(j.type, DEFAULT_NOTE),
                        warning=(movies_text(mv, j.name) + ": once the Trash is emptied its micrographs are gone")
                        if mv else None))
        tot_b += hb
        tot_n += len(heavy)
        cache_b += cb
        ex += [dict(job=j.name, path=prj.rel(p), kind=k, bytes=b) for p, k, b in heavy]
    ex.sort(key=lambda x: -x["bytes"])
    return dict(jobs=per, refused=refused, files=tot_n, bytes=tot_b, caches=cache_b, examples=ex[:examples],
                remote=bool(getattr(prj, "remote", False)))


def _tag(prj, j) -> str:
    k = 1                                              # (free in the Trash and beside the job's folders on their disk)
    while os.path.lexists(os.path.join(prj.root, TRASH, f"{j.name}_cleared{k}")) or any(
            os.path.lexists(os.path.join(top, SIBLING, f"{j.name}_cleared{k}")) for top in (j.path, j.data_path)):
        k += 1
    return f"{j.name}_cleared{k}"


_held_locks = threading.local()
_tlocks: dict = {}
_tl = threading.Lock()


@contextmanager
def _locked(prj):
    """The project's clearing lock: an flock on <root>/.clearing.lock (every process: a dashboard tab, the api, MCP),
    re-entrant in one thread. clear / restore / run_again / empty_trash run under it, their checks too. Taken before
    scheduler.HOLD, never inside it."""
    path = os.path.join(prj.root, LOCK)
    depth = getattr(_held_locks, "d", None)
    if depth is None:
        depth = _held_locks.d = {}
    if depth.get(path):
        depth[path] += 1
        try:
            yield
        finally:
            depth[path] -= 1
        return
    with _tl:
        tl = _tlocks.setdefault(path, threading.Lock())
    with tl:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            depth[path] = 1
            try:
                yield
            finally:
                depth[path] = 0
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _under_lock(fn):
    """fn(prj, ...) under the project's clearing lock (_locked): its checks and its moves in one go."""
    import functools

    @functools.wraps(fn)
    def wrapped(prj, *a, **kw):
        with _locked(prj):
            return fn(prj, *a, **kw)
    return wrapped


def _held(prj, j, path: str, tag: str) -> str:
    return os.path.join(prj.root, TRASH, tag, os.path.relpath(os.path.abspath(path), prj.root))


def _beside(j, src: str, tag: str) -> str:
    """Where a file goes when it cannot be renamed into Trash/ (another file system): .celeris_cleared/<tag>/ in its
    job / data folder, on its own disk."""
    top = j.data_path if os.path.abspath(src).startswith(os.path.abspath(j.data_path) + os.sep) else j.path
    return os.path.join(top, SIBLING, tag, os.path.relpath(src, top))


def _write_manifest(trash: str, j, tag: str, files: list, root: str, state: str = "done"):
    """Trash/<tag>/cleared.json (atomic): state clearing = the journal written before a clear moves anything (each
    file with both places it may be held: held, alt); done = what was moved, where it is."""
    os.makedirs(trash, exist_ok=True)
    tmp = os.path.join(trash, MANIFEST + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(dict(job=j.name, job_id=j.id, tag=tag, root=root, written=time.time(), state=state, files=files),
                  fh, indent=0)
    pathmap.replace(tmp, os.path.join(trash, MANIFEST))


def _move(src: str, dst: str):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.lexists(dst):
        raise FileExistsError(f"{dst} exists already")
    os.rename(src, dst)


def _snapshot(prj, j) -> dict:
    """What a run again is checked against: an Extract's uid set (count + SHA-1 of the sorted uids), a MotionCtf's
    defocus per micrograph (written to data/jNNN_clear_snapshot.json; a summary of it in the clear record)."""
    import numpy as np
    out: dict = {}
    try:
        if j.type == "Extract":
            u = np.sort(np.asarray(prj.table(j, "particles").read()["uid"], np.int64))
            out = dict(particles=int(len(u)), uid_sha1=hashlib.sha1(u.tobytes()).hexdigest())
            q = j.out("clear_uids.npy")                # (8 bytes a particle: which ones a rerun lost or added)
            np.save(q, u)
            out["uids_file"] = prj.rel(q)
        elif j.type == "MotionCtf":
            with prj._db() as c:
                rs = c.execute("SELECT movie_id, defocus_u, defocus_v FROM micrographs WHERE job_id=?", (j.id,)).fetchall()
            out = dict(micrographs=len(rs), defocus={str(int(m)): [u, v] for m, u, v in rs})
    except Exception as e:                             # noqa: BLE001 - no snapshot: the run again is not checked
        return dict(error=f"{type(e).__name__}: {e}")
    if not out:
        return {}
    try:                                               # the code that made the files (job.json at the clear)
        with open(os.path.join(j.path, "job.json"), encoding="utf-8") as fh:
            out["made_by"] = json.load(fh).get("celeris")
    except (OSError, ValueError):
        pass
    p = j.out("clear_snapshot.json")
    tmp = p + f".tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(dict(job=j.name, written=time.time(), **out), fh)
    pathmap.replace(tmp, p)
    return {k: v for k, v in out.items() if k != "defocus"} | dict(file=prj.rel(p))


def _code_version() -> str:
    try:
        from .project import _version
        return _version()
    except Exception:                                  # noqa: BLE001
        return ""


def _audit_paths(prj, paths: list, status: str, note: str):
    """The checksum rows of these files: purged (cleared) / back as they were (restored)."""
    from . import integrity
    try:
        with prj._db() as c:
            for p in paths:
                k = integrity._key(prj, p)
                if status == "purged":
                    c.execute("UPDATE files SET status='purged', note=? WHERE path=?", (note, k))
                else:
                    c.execute("UPDATE files SET status=CASE WHEN sha256 IS NULL THEN 'pending' ELSE 'done' END, note=? "
                              "WHERE path=? AND status='purged'", (note, k))
    except Exception:                                  # noqa: BLE001 - the files have moved: the record still goes in
        pass


@_under_lock
def clear(prj, jobs: list, confirm, delete: bool = False, log=print) -> dict:
    """Clear these jobs: their heavy files (plan) moved to Trash/<job>_clearedK (delete: deleted now), their caches
    deleted, the job flagged (params cleared; a MotionCtf / Extract also purged, so the movie pipeline makes the files
    again). confirm: plan()['files'] as shown to the user - a different number now refuses everything. Returns
    {results: [{job, files, bytes, trash | deleted} | {job, error}], bytes, files}."""
    from . import audit, mapcatalog
    from .project import REBUILDABLE
    from .scheduler import HOLD
    st._not_remote(prj)
    t = os.path.join(prj.root, TRASH)
    if os.path.islink(t) and st.other_project(os.path.realpath(t), prj.root):
        raise ValueError("Trash/ is a link into another project: nothing is moved there")
    with HOLD:                                         # (the dashboard's queue starts nothing meanwhile)
        p = plan(prj, jobs)
        if not st._confirmed(confirm, p["files"]):
            raise ValueError(f"these jobs hold {p['files']:,} files to clear now, not {confirm}: look at the list "
                             "again (nothing was moved)")
        out, tb, tn = [], 0, 0
        for r in p["refused"]:
            out.append(dict(job=r["job"], error=r["why"]))
        for pj in p["jobs"]:
            j = prj.job(pj["id"])
            heavy, caches = files_of(prj, j)
            snap = _snapshot(prj, j) if j.type in EXACT else {}
            tag = _tag(prj, j)
            trash = os.path.join(prj.root, TRASH, tag)
            plan_ = [dict(path=prj.rel(src), held="" if delete else prj.rel(_held(prj, j, src, tag)),
                          alt="" if delete else prj.rel(_beside(j, src, tag)), kind=kind, bytes=sz)
                     for src, kind, sz in heavy]
            if not delete:                             # the journal first: every file and where it may go, so a clear
                _write_manifest(trash, j, tag, plan_, prj.root, state="clearing")   # cut short is restored from it
            was = {k: j.params[k] for k in ("purged",) if k in j.params}
            extra = dict(purged=True) if j.type in REBUILDABLE else {}
            rec = dict(time=time.time(), bytes=sum(x[2] for x in heavy), files=len(heavy),
                       kinds={k: sum(x[2] for x in heavy if x[1] == k) for k in CLEAR_KINDS}, caches=0,
                       trash=None if delete else prj.rel(trash), deleted=bool(delete), tag=tag, failed=0,
                       snapshot=snap, rerun=rerun_kind(prj, j), state="clearing", was=was)
            prj.update_params(j, cleared=rec, **extra)  # (marked before anything moves: readers refused meanwhile)
            moved, failed, b, held = [], [], 0, []
            for (src, kind, sz), f in zip(heavy, plan_):
                try:
                    if delete:
                        os.remove(src)
                        dst = ""
                    else:
                        dst = _held(prj, j, src, tag)
                        try:
                            _move(src, dst)
                        except OSError as e:           # another file system below the project: beside the file
                            if e.errno != errno.EXDEV:
                                raise
                            dst = _beside(j, src, tag)
                            _move(src, dst)
                except OSError as e:
                    failed.append(dict(path=prj.rel(src), error=str(e)))
                    continue
                moved.append(dict(path=f["path"], held=prj.rel(dst) if dst else "", kind=kind, bytes=sz))
                held.append(src)
                b += sz
            for c_, _, _ in caches:
                try:
                    os.remove(c_)
                except OSError:
                    pass
            kinds = {k: sum(m["bytes"] for m in moved if m["kind"] == k) for k in CLEAR_KINDS}
            j = prj.job(j.id)
            if not moved:                              # nothing went: the job as it was
                shutil.rmtree(trash, ignore_errors=True)
                j.params.pop("cleared", None)
                j.params.pop("purged", None)
                j.params.update(was)
                prj.update_params(j)
                out.append(dict(job=j.name, error="nothing was moved" + (f": {failed[0]['error']}" if failed else "")))
                continue
            if not delete:
                _write_manifest(trash, j, tag, moved, prj.root)
            rec.update(time=time.time(), bytes=b, files=len(moved), kinds=kinds, caches=sum(x[2] for x in caches),
                       failed=len(failed))
            rec.pop("state", None)
            prj.update_params(j, cleared=rec)
            mapcatalog.drop_job(prj, j.id)
            _audit_paths(prj, held, "purged", f"cleared ({tag})")
            audit.record(prj, "data.cleared", j, bytes=b, files=len(moved), kinds=kinds, deleted=bool(delete),
                         trash=rec["trash"], n_failed=len(failed))
            log(f"[clear] {j.name}: {len(moved):,} files, {_gb(b)} {'deleted' if delete else 'to ' + prj.rel(trash)}")
            out.append(dict(job=j.name, files=len(moved), bytes=b, **({"deleted": True} if delete else {"trash": rec["trash"]}),
                            failed=failed[:10]))
            tb += b
            tn += len(moved)
        prj.write_index()
    return dict(results=out, bytes=tb, files=tn, deleted=bool(delete))


def restore_refusal(prj, j) -> str | None:
    """Why a cleared job's files cannot be put back from the Trash (None: they can). A run again of a MotionCtf /
    Extract keeps the job's own record; any other job's run again moved the cleared run to Trash/<job>_runK
    (rerun_after_clear old_run): Restore puts that run back too, so it needs it and its catalog rows."""
    c = info(j)
    if not c:
        return f"{j.name} is not cleared"
    if c.get("deleted") or not c.get("trash"):
        return f"{j.name}'s cleared files were deleted (the Trash was emptied): Run again makes them again"
    if not os.path.isfile(os.path.join(prj.abs(c["trash"]), MANIFEST)):
        return f"{j.name}: the Trash no longer holds its files ({c['trash']}): Run again makes them again"
    if not (j.params or {}).get("cleared"):
        from .project import RUN_ROWS
        old = ((j.params or {}).get("rerun_after_clear") or {}).get("old_run")
        if not old or not os.path.isdir(prj.abs(old)):
            return (f"{j.name}'s cleared run ({old or 'its folder'}) is no longer in the Trash: Run again makes it "
                    "again")
        if not os.path.isfile(os.path.join(prj.abs(old), RUN_ROWS)):
            return (f"{j.name}'s cleared run in {old} was moved there before runs kept their catalog rows: it cannot "
                    "be put back exactly; Run again makes it again")
    return None


@_under_lock
def restore(prj, ref, log=print) -> dict:
    """Rename a cleared job's files back from the Trash (exact, no run). A file whose place is taken stays there."""
    from . import audit, mapcatalog
    st._not_remote(prj)
    j = prj.job(ref)
    if j.status in ACTIVE:
        raise ValueError(f"{j.name} is {j.status}: it is being made again (stop it first to restore instead)")
    why = restore_refusal(prj, j)
    if why:
        raise ValueError(why)
    c = info(j)
    try:
        with open(os.path.join(prj.abs(c["trash"]), MANIFEST), encoding="utf-8") as fh:
            files = json.load(fh)["files"]
    except (OSError, ValueError, KeyError):
        raise ValueError(f"{j.name}: the Trash no longer holds its files ({c['trash']}): Run again makes them again")
    if not (j.params or {}).get("cleared"):            # a run again (not MotionCtf / Extract) stopped or failed: its
        rr = dict(j.params.get("rerun_after_clear") or {})                  # partial run goes to Trash, the cleared
        with prj.reserve(j, "restored") as held:                            # run comes back (folder, data, rows) -
            prj.clear_run(j, reason="restore: the stopped run again", reserved=held)    # one reservation (reserve)
            prj.restore_run(j, prj.abs(rr["old_run"]), reason=f"restored ({c.get('tag')})")
            j = prj.job(j.id)
            j.params.pop("rerun_after_clear", None)
            j.params["cleared"] = c
            prj.update_params(j)
            prj.set_status(prj.job(j.id), "finished", {k: v for k, v in prj.summary_of(j).items() if k != "error"})
        log(f"[clear] {j.name}: its cleared run is back from {rr['old_run']} (the stopped run again: Trash)")
    back, failed, paths, there = 0, [], [], 0
    for f in files:                                    # (a journal of a clear cut short, or a restore cut short: each
        dst = prj.abs(f["path"])                       # file where it is now - held, beside it, or never moved)
        src = next((prj.abs(h) for h in (f.get("held"), f.get("alt")) if h and os.path.lexists(prj.abs(h))), None)
        try:
            if src is None:
                if os.path.lexists(dst):               # never moved, or back already
                    there += 1
                    continue
                raise FileNotFoundError(f"{f['path']}: not in the Trash ({f.get('held')})")
            if os.path.lexists(dst):
                raise FileExistsError(f"{f['path']} is there already")
            _move(src, dst)
        except OSError as e:
            failed.append(dict(path=f["path"], error=str(e)))
            continue
        back += 1
        paths.append(dst)
    if failed and not back:
        raise ValueError(f"nothing came back: {failed[0]['error']}")
    j = prj.job(j.id)
    if not failed and j.status in ACTIVE:            # (queued meanwhile another way: its run decides, not this)
        failed.append(dict(path="", error=f"{j.name} is {j.status} now: its clear mark stays"))
    if not failed:
        j.params.pop("cleared", None)
        r = j.params.pop("rerun_after_clear", None)      # a run again that was stopped or failed: back as it was
        extra = dict(purged=False) if j.params.get("purged") else {}
        extra.update(c.get("was") or {})               # (purged as before the clear)
        prj.update_params(j, **extra)
        if r and not r.get("done") and j.status != "finished":
            sm = {k: v for k, v in prj.summary_of(j).items() if k != "error"}
            prj.set_status(prj.job(j.id), "finished", sm)
        shutil.rmtree(prj.abs(c["trash"]), ignore_errors=True)
        for top in (j.path, j.data_path):
            d = os.path.join(top, SIBLING, c.get("tag", ""))
            if c.get("tag") and os.path.isdir(d) and not os.path.islink(d):
                shutil.rmtree(d, ignore_errors=True)
    mapcatalog.index_job(prj, prj.job(j.id))
    _audit_paths(prj, paths, "restored", f"restored ({c.get('tag')})")
    audit.record(prj, "data.clear_restored", j, files=back, n_failed=len(failed), trash=c.get("trash"))
    log(f"[clear] {j.name}: {back:,} files restored, {len(failed)} failed")
    prj.write_index()
    return dict(job=j.name, restored=back, failed=failed[:20], n_failed=len(failed), already_there=there)


# ------------------------------------------------------------------------------------------------ Trash
def trash_entries(prj) -> list[dict]:
    """What the Trash holds, by top-level entry: name, what (cleared files / a deleted job / a stopped run), bytes,
    the job it belongs to. Walks Trash/ (storage's cached folder walk): on request, never on a poll."""
    d = os.path.join(prj.root, TRASH)
    out = []
    try:
        es = sorted(os.scandir(d), key=lambda e: e.name)
    except OSError:
        return []
    reg, refs = _links_registry(prj), _link_refs(prj)
    for e in es:
        try:
            if e.is_symlink():
                b = 0
            elif e.is_dir():
                b = sum(st._walk(e.path, None, False, False, kind="trash")[0].values())
            else:
                b = e.stat(follow_symlinks=False).st_size
        except OSError:
            continue
        n = e.name
        if n.startswith(LINKS):                        # (the registry of linked folders moved here)
            continue
        what = ("cleared files" if os.path.isfile(os.path.join(e.path, MANIFEST))
                else "an earlier run" if re.search(r"_run\d+$", n) else "a deleted job")
        lk = [linked_target(prj, q, reg, refs) for q in _links_in(e.path)]
        ours = [x for x in lk if x["ours"]]
        kept = [dict(target=x["target"], bytes=x["bytes"], why=x["why"],
                     note=f"kept on {x['disk']}: not ours to delete ({_gb(x['bytes'])})") for x in lk if not x["ours"]]
        if kept:
            what += "; " + "; ".join(k["note"] for k in kept)
        out.append(dict(name=n, what=what, bytes=int(b) + sum(x["bytes"] for x in ours), link=e.is_symlink(),
                        linked=[dict(target=x["target"], bytes=x["bytes"]) for x in ours], kept=kept))
    for i in prj.jobs()["id"]:                         # files beside a linked data folder on another disk - of every
        j = prj.job(int(i))                            # job, also one whose clear mark a run again has taken off
        for top in (j.path, j.data_path):
            sd = os.path.join(top, SIBLING)
            if not os.path.isdir(sd) or os.path.islink(sd):
                continue
            try:
                tags = sorted(e.name for e in os.scandir(sd) if e.is_dir(follow_symlinks=False))
            except OSError:
                continue
            why = st.link_refusal(prj, sd)
            for tag in tags:
                s = os.path.join(sd, tag)
                b = sum(st._walk(s, None, False, False, kind="trash")[0].values())
                out.append(dict(name=prj.rel(s), what="cleared files (another disk)"
                                + (f"; kept on {_disk(s)}: not ours to delete" if why else ""), bytes=int(b),
                                link=False, **({"kept": [dict(target=os.path.realpath(s), bytes=int(b), why=why)]}
                                               if why else {})))
    return out


def _cleared_jobs(prj) -> list[dict]:
    """Jobs holding a clear record: {job, cleared, key} - key "cleared" (params cleared) or "rerun" (the record of
    a run again that has not finished: rerun_after_clear.cleared)."""
    rows = prj.jobs()
    out = []
    for i in sorted(marked_ids(rows)):
        j = prj.job(i)
        c = (j.params or {}).get("cleared")
        if c:
            out.append(dict(job=j, cleared=c, key="cleared"))
        elif info(j):
            out.append(dict(job=j, cleared=info(j), key="rerun"))
    return out


@_under_lock
def empty_trash(prj, confirm, names: list | None = None, log=print) -> dict:
    """Delete the Trash for good (names: only these entries) - deleted jobs, earlier runs, cleared files. confirm: the
    number of entries, as shown. Cleared jobs whose files go are marked deleted (Restore no longer possible; Run again
    still is). A link in the Trash is removed, never followed."""
    from . import audit
    st._not_remote(prj)
    ents = trash_entries(prj)
    if names is not None:
        want = set(names)
        ents = [e for e in ents if e["name"] in want]
    if not ents:
        raise ValueError("the Trash is empty")
    if not st._confirmed(confirm, len(ents)):
        raise ValueError(f"the Trash holds {len(ents)} entries now, not {confirm}: look again (nothing was deleted)")
    d = os.path.realpath(os.path.join(prj.root, TRASH))
    if os.path.islink(os.path.join(prj.root, TRASH)) and st.other_project(d, prj.root):
        raise ValueError("Trash/ is a link into another project: not touched")
    gone, b, failed, kept, freed_elsewhere = [], 0, [], [], []
    reg, refs = _links_registry(prj), _link_refs(prj)
    for e in ents:
        p = prj.abs(e["name"]) if "/" in e["name"] else os.path.join(prj.root, TRASH, e["name"])
        if "/" in e["name"] and (why := st.link_refusal(prj, p)):     # cleared files beside a linked folder: only
            kept.append(dict(name=e["name"], target=os.path.realpath(p), bytes=e["bytes"], why=why))   # when ours
            continue
        try:
            for q in ([] if "/" in e["name"] else _links_in(p)):     # a job's folder linked to another disk: its
                x = linked_target(prj, q, reg, refs)                   # target goes too - only when ours
                if x["ours"]:
                    shutil.rmtree(x["target"])
                    freed_elsewhere.append(x["target"])
                else:
                    kept.append(dict(name=e["name"], target=x["target"], bytes=x["bytes"], why=x["why"]))
                reg.pop(_link_key(prj, q), None)
            if os.path.islink(p) or os.path.isfile(p):
                os.unlink(p)
            else:
                shutil.rmtree(p)
        except OSError as x:
            failed.append(dict(name=e["name"], error=str(x)))
            continue
        gone.append(e["name"])
        b += e["bytes"]
    gone_set = set(gone)
    for c in _cleared_jobs(prj):                       # their files are gone (all, or the part on another disk):
        r = c["cleared"]                               # Restore cannot bring them back
        held = r.get("trash")
        side = bool(r.get("tag")) and any(prj.rel(os.path.join(top, SIBLING, r["tag"])) in gone_set
                                          for top in (c["job"].path, c["job"].data_path))
        if held and (not os.path.isdir(prj.abs(held)) or side):
            j = prj.job(c["job"].id)
            new = dict(r, trash=None, deleted=True, emptied=time.time())
            if c["key"] == "cleared":
                prj.update_params(j, cleared=new)
            else:
                prj.update_params(j, rerun_after_clear=dict(j.params.get("rerun_after_clear") or {}, cleared=new))
    _write_links(prj, reg)
    audit.record(prj, "data.trash_emptied", None, entries=gone, bytes=b, n_failed=len(failed),
                 linked_freed=freed_elsewhere, linked_kept=[k["target"] for k in kept])
    log(f"[clear] Trash: {len(gone)} entries deleted ({_gb(b)}), {len(failed)} failed"
        + (f", {len(kept)} linked folders kept (not ours to delete)" if kept else ""))
    return dict(deleted=len(gone), bytes=b, failed=failed[:20], names=gone, linked_freed=freed_elsewhere, kept=kept)


# ------------------------------------------------------------------------------------------------ linked folders
# A job or data folder that is a link to another disk goes to Trash as the link (delete_job, clear_run): emptying the
# Trash removed the link and left the files. note_link (at the move) writes a marker into the target (MARK: this
# project, the job, a random token) and records the link in Trash/LINKS; emptying deletes the target too when it is
# still that folder (marker and token), lies in no project (neither another one nor this one's tree), is no mount
# point, no other link of the project (jobs/, data/, the Trash) reaches into or around it, and it carries this
# project's and this job's ownership mark (storage.OWNER: written when the job ran through the link, never at the
# move - a link copied verbatim from another project reaches that project's folder, and a mark made only when the
# link is trashed would claim it). Else the link alone is removed, the target kept and listed
# as "kept on <disk>: not ours to delete" with the reason. note_link writes no MARK into a folder another project or
# job owns or marked.
LINKS = ".celeris_links.json"
MARK = ".celeris_trashed.json"


def _link_key(prj, link: str) -> str:
    return os.path.relpath(os.path.abspath(link), os.path.join(os.path.abspath(prj.root), TRASH))


def _links_registry(prj) -> dict:
    try:
        with open(os.path.join(prj.root, TRASH, LINKS), encoding="utf-8") as fh:
            return json.load(fh) or {}
    except (OSError, ValueError):
        return {}


def _write_links(prj, reg: dict):
    d = os.path.join(prj.root, TRASH)
    if not os.path.isdir(d):
        return
    p = os.path.join(d, LINKS)
    if not reg:
        try:
            os.remove(p)
        except OSError:
            pass
        return
    tmp = p + f".tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(reg, fh)
    pathmap.replace(tmp, p)


def note_link(prj, link: str, job) -> None:
    """A folder of job that is a link, just moved into the Trash: its target marked as this job's (MARK) and the link
    recorded (LINKS), so that emptying the Trash may free it. Never raises."""
    try:
        if not os.path.islink(link):
            return
        import uuid
        target = os.path.realpath(link)
        token, why = uuid.uuid4().hex, ""
        root = os.path.realpath(prj.root)
        try:
            with open(os.path.join(target, MARK), encoding="utf-8") as fh:
                old = json.load(fh)
        except (OSError, ValueError):
            old = {}
        if why := _owner_why(prj, target, job.id):     # (another project's folder: nothing written into it)
            token = None
        elif old and (old.get("project") != root or str(old.get("job_id")) != str(job.id)):
            token, why = None, "its marker is another project's or job's"     # (never written over)
        else:
            try:
                with open(os.path.join(target, MARK), "w", encoding="utf-8") as fh:
                    json.dump(dict(project=root, job_id=int(job.id), job=job.name, token=token, time=time.time()), fh)
            except OSError:
                token = None                           # (a target we cannot write: never deleted)
        reg = _links_registry(prj)
        reg[_link_key(prj, link)] = dict(target=target, token=token, job_id=int(job.id), job=job.name, time=time.time(),
                                         **({"why": why} if why else {}))
        _write_links(prj, reg)
    except Exception as e:                             # noqa: BLE001 - the move is done; the target is only kept
        print(f"[trash] {link}: link not recorded ({type(e).__name__}: {e})", flush=True)


def _links_in(path: str) -> list[str]:
    """The links in a Trash entry (the entry itself when it is one), none followed."""
    if os.path.islink(path):
        return [path]
    out = []
    if os.path.isdir(path):
        for dp, dns, fs in os.walk(path):
            for n in dns + fs:
                q = os.path.join(dp, n)
                if os.path.islink(q):
                    out.append(q)
            dns[:] = [n for n in dns if not os.path.islink(os.path.join(dp, n))]
    return out


def _link_refs(prj) -> list:
    """(link, its real target) of every link in jobs/, data/ and the Trash."""
    out = []
    for sub in ("jobs", "data"):
        d = os.path.join(prj.root, sub)
        try:
            names = os.listdir(d)
        except OSError:
            continue
        for n in names:
            q = os.path.join(d, n)
            if os.path.islink(q):
                out.append((os.path.abspath(q), os.path.realpath(q)))
    d = os.path.join(prj.root, TRASH)
    try:
        names = os.listdir(d)
    except OSError:
        names = []
    for n in names:
        for q in _links_in(os.path.join(d, n)):
            out.append((os.path.abspath(q), os.path.realpath(q)))
    return out


def _within(a: str, b: str) -> bool:
    return a == b or a.startswith(b.rstrip(os.sep) + os.sep)


def _disk(p: str) -> str:
    q = os.path.abspath(p)
    while not os.path.ismount(q) and os.path.dirname(q) != q:
        q = os.path.dirname(q)
    return q


def linked_target(prj, link: str, reg: dict | None = None, refs: list | None = None) -> dict:
    """A link in the Trash and what emptying does with its target: {link, target, bytes, disk, ours, why}."""
    reg = _links_registry(prj) if reg is None else reg
    refs = _link_refs(prj) if refs is None else refs
    target = os.path.realpath(link)
    out = dict(link=link, target=target, bytes=0, disk=_disk(target), ours=False, why="")
    if not os.path.isdir(target):
        out["why"] = "its target is gone or no folder"
        return out
    try:
        out["bytes"] = int(sum(st._walk(target, None, False, False, kind="trash")[0].values()))
    except OSError:
        pass
    rec = reg.get(_link_key(prj, link)) or {}
    root = os.path.realpath(prj.root)
    try:
        with open(os.path.join(target, MARK), encoding="utf-8") as fh:
            mk = json.load(fh)
    except (OSError, ValueError):
        mk = {}
    me = os.path.abspath(link)

    def where() -> str:                            # what its place alone says
        if _within(target, root) or _within(root, target):
            return "inside this project's folder"
        if st.other_project(target, prj.root) or st.other_project(link, prj.root):
            return "inside another project"        # (or reached through one: a link to its link)
        if os.path.ismount(target):
            return "a mount point"
        return next((f"{q} links to it too" for q, t in refs if q != me and (_within(t, target) or _within(target, t))),
                    "")
    if not rec or not rec.get("token"):
        why = (rec.get("why") and (where() or rec["why"])) or "not recorded when it was moved here"
    elif rec.get("target") != target:
        why = "another folder than the one moved here"
    elif (mk.get("token") != rec["token"] or mk.get("project") != root
          or int(mk.get("job_id", -1)) != int(rec.get("job_id", -2))):
        why = "its marker is not this job's"
    else:
        why = where() or _owner_why(prj, target, rec.get("job_id"))
    out.update(ours=not why, why=why)
    return out


def _owner_why(prj, target: str, job_id) -> str:
    """'' when target carries this project's ownership mark for job job_id (storage.OWNER), else why not."""
    mk = st.read_owner(target)
    if not mk:
        return ("it carries no mark that this project made it (a link copied from another project looks the same; a "
                "link in Trash/ is never claimed: delete the folder by hand if it is this project's - before a job is "
                "deleted, Claim linked folders… or celeris claim-storage marks its folder)")
    if mk.get("project") != os.path.realpath(prj.root):
        return f"made by another project ({mk.get('project')})"
    if str(mk.get("job_id")) != str(job_id):
        return f"made by {'no single job' if mk.get('job_id') is None else 'job ' + str(mk['job_id'])} of this project"
    return ""


# ------------------------------------------------------------------------------------------------ run again
def _numbers(s: dict) -> dict:
    keys = ("resolution_a", "resolution_interp_a", "particles", "n_particles", "micrographs", "classes", "bfactor")
    return {k: s[k] for k in keys if isinstance(s.get(k), (int, float))}


def missing_movies(prj, j) -> dict | None:
    """The movies (or single images) a MotionCtf job's micrographs were made from that are no longer where the
    catalog has them: {missing, total, example, folder}; None when all are there or the job reads no movies
    (micrographs imported in place). A cleared MotionCtf cannot be made again without them - only restored."""
    if j.type != "MotionCtf" or (j.params or {}).get("in_place"):
        return None
    with prj._db() as c:
        rows = c.execute("SELECT m.path FROM micrographs g JOIN movies m ON m.id = g.movie_id WHERE g.job_id = ?",
                         (j.id,)).fetchall()
    paths = [prj.abs(r[0]) for r in rows if r[0]]
    gone = [q for q in paths if not os.path.exists(q)]
    if not gone:
        return None
    return dict(missing=len(gone), total=len(paths), example=gone[0], folder=os.path.dirname(gone[0]))


def movies_text(m: dict, name: str) -> str:
    return (f"{m['missing']} of {m['total']} movies of {name} are no longer on disk (e.g. {m['example']}): it cannot "
            f"be made again from them")


def rerun_refusal(prj, j, confirm: bool = False, as_new: bool = False) -> str | None:
    """Why a cleared job cannot run again (now / in place); None when it can."""
    if getattr(prj, "remote", False):
        return "refused on a cluster node"
    s = state(j)
    if s is None:
        return f"{j.name} is not cleared"
    if s == "rerunning":
        return f"{j.name} is {j.status} already: it is being made again"
    if (j.params or {}).get("live"):
        return f"{j.name} is a Live session's job"
    if j.type in NEVER:
        return f"{j.type} jobs are not run again"
    from .scheduler import retired_refusal
    if why := retired_refusal(prj, j):              # (a job type or setting this version does not have)
        return why
    mv = missing_movies(prj, j)
    if mv:
        held = info(j).get("trash") and not info(j).get("deleted")
        return movies_text(mv, j.name) + (": Restore from Trash puts its micrographs back" if held else
                                          ": put the movies back where they were, then Run again")
    if j.type in EXACT or as_new:
        return None
    from .jobs import registry
    if registry().get(j.type) is None:
        return f"{j.type} jobs are not run again here (make a new one)"
    users = [prj.job(n) for n in prj.dependents(j)]
    act = [u for u in users if u.status in ACTIVE]
    if act:
        return f"{', '.join(u.name for u in act)} ({act[0].status}) reads it: run it again when that has ended"
    fin = [u for u in users if u.status == "finished"]
    if fin and rerun_kind(prj, j, [u.name for u in users]) == "as_new":
        return (f"{', '.join(u.name for u in fin)} chose from {j.name}'s classes, whose numbers a new run can change: "
                f"run it again as a new job instead (same inputs and settings; the jobs after it keep the cleared one)")
    if fin and not confirm:
        return (f"{', '.join(u.name for u in fin)} used {j.name}'s results; running it again in place replaces them: "
                f"{DEFAULT_NOTE.replace('<job>', j.name)}. Confirm to run it again")
    return None


def chain_of(prj, j) -> list:
    """The cleared jobs a job needs (and theirs in turn), inputs first, then the job: the order to run them again."""
    order, seen = [], set()

    def visit(k):
        if k.id in seen:
            return
        seen.add(k.id)
        for n in job_needs(prj, k):
            if n["state"] == "cleared" and n["id"] != k.id:
                visit(prj.job(n["id"]))
        if state(k) == "cleared":
            order.append(k)
    visit(j)
    return order


def _rerun_record(prj, k) -> tuple[dict, dict]:
    """(the rerun_after_clear record of a run again starting now, the one of a stopped / failed run again or {})."""
    prev = dict(k.params.get("rerun_after_clear") or {})
    prev = prev if prev and not prev.get("done") else {}
    c = dict(k.params.get("cleared") or prev.get("cleared") or {})
    return dict(cleared=c, started=time.time(), before=prev.get("before") or _numbers(prj.summary_of(k)),
                exact=k.type in EXACT, note=RERUN_NOTE.get(k.type, DEFAULT_NOTE.replace("<job>", k.name))), prev


def _job_rows(prj, k) -> dict:
    """A job's catalog rows that Project.clear_run deletes, to put back if a run again is undone."""
    out = {}
    with prj._db() as c:
        for t in ("micrographs", "picks", "chunks"):
            cur = c.execute(f"SELECT * FROM {t} WHERE job_id=?", (k.id,))
            out[t] = ([d[0] for d in cur.description], cur.fetchall())
    return out


def _undo(prj, undo: list) -> str:
    """run_again's steps taken back, last first: parameters as they were, a new job cancelled and moved to the Trash,
    an earlier run moved back by Project.clear_run put back (folders, catalog rows). Returns what could not be."""
    left = []
    for u in reversed(undo):
        try:
            if u[0] == "params":
                k = prj.job(u[1])
                k.params.clear()
                k.params.update(u[2])
                prj.update_params(k)
            elif u[0] == "job":
                prj.set_status(prj.job(u[1]), "cancelled")
                prj.delete_job(u[1], force=True)
            elif u[0] == "run":
                k, dst, rows = prj.job(u[1]), u[2], u[3]
                for sub, top in (("job", k.path), ("data", k.data_path)):
                    if os.path.lexists(os.path.join(dst, sub)):
                        if os.path.isdir(top) and not os.path.islink(top):
                            shutil.rmtree(top)       # (the fresh folder clear_run made: job.json, summary.json)
                        shutil.move(os.path.join(dst, sub), top)
                with prj._db() as c:
                    for t, (cols, rs) in rows.items():
                        if rs:
                            c.executemany(f"INSERT INTO {t} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                                          rs)
                from .project import RUN_ROWS
                if os.path.exists(os.path.join(dst, RUN_ROWS)):     # (clear_run's copy of the rows: put back above)
                    os.remove(os.path.join(dst, RUN_ROWS))
                os.rmdir(dst)
                from . import mapcatalog
                mapcatalog.index_job(prj, prj.job(k.id))
        except Exception as e:                         # noqa: BLE001
            left.append(f"{u[0]} of job {u[1]}: {type(e).__name__}: {e}")
    return "; ".join(left)


@_under_lock
def run_again(prj, ref, chain: bool = False, confirm: bool = False, as_new: bool = False, log=print) -> dict:
    """Queue a cleared job to make its files again from its stored settings and inputs (in place, as the module's
    docstring says; as_new: a new job with the same inputs and settings). chain: the cleared inputs it needs first, in
    order. Returns {queued: [job names], order, notes}; nothing is queued when any of them is refused."""
    from .scheduler import HOLD
    j = prj.job(ref)
    order = chain_of(prj, j) if chain else [j]
    if not order:
        raise ValueError(f"{j.name} is not cleared, nor any input it needs")
    if not chain:
        miss = [n for n in job_needs(prj, j) if n["state"] == "cleared" and n["id"] != j.id]
        if miss:
            raise ValueError(blocked_text(miss, j.name) + " - or run the chain again (chain=True)")
    for k in order:
        why = rerun_refusal(prj, k, confirm=confirm, as_new=as_new and k.id == j.id)
        if why:
            raise ValueError(why)
    queued, notes, undo, ids = [], {}, [], {}
    from .scheduler import queue_rerun
    from contextlib import ExitStack
    with HOLD, ExitStack() as reserved:                # all or nothing: everything made, then everything queued (each job
        ks = [prj.job(k.id) for k in order]            # cleared here reserved until queued: Project.reserve)
        new_k = [k for k in ks if as_new and k.id == j.id and k.type not in EXACT]
        try:
            for k in [k for k in ks if k.type in EXACT and k not in new_k]:   # (each step undone if a later one fails)
                undo.append(("params", k.id, json.loads(json.dumps(k.params, default=str))))
                prj.update_params(k, rerun_after_clear=_rerun_record(prj, k)[0])
                ids[k.id] = k.id
            for k in new_k:                            # a new job with its inputs and settings (not queued yet)
                n = queue_rerun(prj, k, queue=False)
                undo.append(("job", n.id))
                ids[k.id] = n.id
                notes[n.name] = f"a new job with {k.name}'s inputs and settings"
            for k in [k for k in ks if k.type not in EXACT and k not in new_k]:
                held = reserved.enter_context(prj.reserve(k, "run again"))
                k = prj.job(k.id)
                rec, prev = _rerun_record(prj, k)
                old = json.loads(json.dumps(k.params, default=str))
                rows = _job_rows(prj, k)
                k.params.pop("cleared", None)
                k.params["rerun_after_clear"] = rec
                k.params["results_rev"] = int(k.params.get("results_rev") or 0) + 1   # (inputver: made again - the
                k.params.pop("input_seen", None)                                       # jobs made from it are stale)
                prj.update_params(k)
                undo.append(("params", k.id, old))
                dst = prj.clear_run(k, reason="run again after clear", reserved=held)
                undo.append(("run", k.id, dst, rows))
                k = prj.job(k.id)
                rec["old_run"] = prev.get("old_run") or prj.rel(dst)       # the run that was cleared
                if prev.get("old_run"):                                       # what the stopped run made
                    rec["stopped_runs"] = prev.get("stopped_runs", []) + [prj.rel(dst)]
                prj.update_params(k, rerun_after_clear=rec)
                ids[k.id] = k.id
        except Exception as e:                         # noqa: BLE001 - put back, said
            left = _undo(prj, undo)
            raise ValueError(f"{e} - nothing was queued" + (f" ({left})" if left else "")) from e
        for k in ks:                                   # inputs first
            q = prj.job(ids[k.id])
            prj.set_status(q, "queued")
            queued.append(q.name)
            if q.id == k.id:
                notes[q.name] = RERUN_NOTE.get(k.type, DEFAULT_NOTE.replace("<job>", k.name))
            log(f"[clear] {q.name}: queued to run again "
                f"({'exact' if k.type in EXACT else 'a new run' if q.id == k.id else 'a new job'})")
    return dict(queued=queued, order=[k.name for k in order], notes=notes)


def after_run(prj, job) -> dict | None:
    """After a job ran: a run again after a clear checked against what it was (EXACT: uid set / defocus; others: the
    key numbers before and after) and its clear mark taken off. Called by scheduler.run_job; never raises."""
    try:
        j = prj.job(job.id if hasattr(job, "id") else job)
        r = dict(j.params.get("rerun_after_clear") or {})
        if not r or r.get("done") or j.status != "finished":
            return None
        if j.type in EXACT and j.params.get("purged"):
            r["note_after"] = "not every file was made again (the job is still marked purged): Run again once more"
            prj.update_params(j, rerun_after_clear=r)
            return r
        c = r.get("cleared") or j.params.get("cleared") or {}
        check = _check(prj, j, c.get("snapshot") or {})
        r.update(done=True, finished=time.time(), after=_numbers(prj.summary_of(j)), check=check)
        j.params.pop("cleared", None)
        j.params["rerun_after_clear"] = r
        prj.update_params(j)
        return r
    except Exception as e:                             # noqa: BLE001 - the job ran; the check is a record
        print(f"[clear] after the run of {getattr(job, 'name', job)}: {type(e).__name__}: {e}", flush=True)
        return None


def rebuilt(prj, job) -> dict | None:
    """After pipeline.rebuild (not a run again) made a cleared MotionCtf / Extract's files again: once it is no longer
    purged, its clear mark comes off (kept as rebuilt_after_clear, with the same check as a run again). Its cleared
    files stay in the Trash for Empty Trash. Called by pipeline.finish; never raises."""
    try:
        j = prj.job(job.id if hasattr(job, "id") else job)
        c = j.params.get("cleared")
        rr = j.params.get("rerun_after_clear") or {}    # (done: an earlier run again's record, cleared since)
        if not c or j.params.get("purged") or (rr and not rr.get("done")) or j.status != "finished":
            return None
        r = dict(cleared=c, finished=time.time(), check=_check(prj, j, c.get("snapshot") or {}))
        j.params.pop("cleared", None)
        j.params["rebuilt_after_clear"] = r
        prj.update_params(j)
        return r
    except Exception as e:                             # noqa: BLE001 - the job ran; this is its record
        print(f"[clear] after the rebuild of {getattr(job, 'name', job)}: {type(e).__name__}: {e}", flush=True)
        return None


def _check(prj, j, snap: dict) -> dict:
    import numpy as np
    if j.type == "Extract" and snap.get("uid_sha1"):
        u = np.sort(np.asarray(prj.table(j, "particles").read()["uid"], np.int64))
        same = hashlib.sha1(u.tobytes()).hexdigest() == snap["uid_sha1"]
        out = dict(exact_uids=bool(same), particles_before=snap.get("particles"), particles_after=int(len(u)))
        if not same and snap.get("uids_file"):
            try:
                old = np.load(prj.abs(snap["uids_file"]))
                out.update(lost=int(np.setdiff1d(old, u).size), added=int(np.setdiff1d(u, old).size))
            except (OSError, ValueError):
                pass
        made, now = (snap.get("made_by") or ""), _code_version()
        if not same and made and made != now:
            out["code"] = f"first made by Celeris {made}, made again by {now}: the difference may be a change in the code"
        return out
    if j.type == "MotionCtf" and snap.get("file"):
        try:
            with open(prj.abs(snap["file"]), encoding="utf-8") as fh:
                old = json.load(fh).get("defocus") or {}
        except (OSError, ValueError):
            return dict(error="the snapshot is gone")
        with prj._db() as c:
            rs = c.execute("SELECT movie_id, defocus_u, defocus_v FROM micrographs WHERE job_id=?", (j.id,)).fetchall()
        d = [max(abs((u or 0) - (old[str(int(m))][0] or 0)), abs((v or 0) - (old[str(int(m))][1] or 0)))
             for m, u, v in rs if str(int(m)) in old]
        return dict(micrographs_before=len(old), micrographs_after=len(rs), same_micrographs=len(d) == len(old) == len(rs),
                    max_defocus_change_a=round(float(max(d)), 3) if d else None,
                    median_defocus_change_a=round(float(np.median(d)), 3) if d else None)
    return {}


def job_state(prj, ref) -> dict:
    """For a job page: its clear record, how it runs again and why not, what it needs that was cleared, the chain."""
    j = prj.job(ref)
    rows = prj.jobs()
    marked = marked_ids(rows)
    n = job_needs(prj, j, marked) if marked else []
    s = state(j)
    out = dict(job=j.name, state=s, cleared=info(j) or None, rerun_after_clear=j.params.get("rerun_after_clear"),
               needs=n, note=RERUN_NOTE.get(j.type, DEFAULT_NOTE.replace("<job>", j.name)))
    if s == "cleared":
        out["rerun"] = rerun_kind(prj, j)
        out["refusal"] = rerun_refusal(prj, j, confirm=True)
        out["needs_confirm"] = rerun_refusal(prj, j) is not None and out["refusal"] is None
        out["chain"] = [k.name for k in chain_of(prj, j)]
        out["users"] = prj.dependents(j)
        why = restore_refusal(prj, j)                  # what restore takes (a stopped run again too: its run back)
        out["restorable"] = why is None
        out["restore_refusal"] = why
        out["interrupted"] = info(j).get("state") == "clearing"    # a clear cut short (its journal): Restore / Run again
    elif n:
        out["chain"] = [k.name for k in chain_of(prj, j)]
    return out
