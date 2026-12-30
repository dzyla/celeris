# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Project storage: what the project's folder holds, by kind and per job, and the clean-ups (Project -> Compute &
storage, "Project storage": web/compute.js, storage_api.py).

Sizes are measured on a thread of their own when asked (`measure`), never on a poll: the page shows "measuring…" with
the jobs done so far and reads the last result (`state`). Each folder's own files are kept with the folder's mtime
(`_DIRS`), so a second measurement re-reads only folders that changed (a file added, removed or renamed onto - every
Celeris write is a rename) and those of active jobs (a growing log); a 5,000-movie MotionCtf's Micrographs / Preview /
Stats folders are read once. Symbolic links inside a folder are not followed (ExportParticles links its stacks into its
job folder: counted once, in data/); a job or data folder that is itself a link (to another disk) is measured and
shown as a link with its target, and nothing is ever removed through it when that target lies in another project.

Kinds: micrographs (a MotionCtf / TomoMotionCtf data folder's .mrc), particles (.mrcs stacks), maps (other .mrc:
maps, masks, tomograms), caches (the dashboard's previews, map snapshots, 3D payloads, tomogram views, tilt previews,
the viewers' CPU-denoised pictures, Starred zips: made again when asked for), logs (*.log), trash (Trash/: deleted jobs, kept until emptied by hand),
backups (backups/: the catalog's backups and damaged catalogs set aside by a repair, catalogdb.py), other. The movies Import registers stay where they are and are not counted (they are not in the project's folder).

Clean-ups, each refusing what it must not touch:
  purge(project, jobs)        Project.purge: a MotionCtf / Extract job's micrographs / stacks (REBUILDABLE, not
                              imported, not running); pipeline.rebuild makes them again from the recorded parameters
  micfree.free / rebuild      a running (Live) MotionCtf's micrographs, or one that running jobs read, one at a time
                              once every job reading them has done them (each job's `free` in the measurement)
  clear_caches(project, jobs) the cache folders' files (not of running jobs); regenerated when a page asks
  delete(project, jobs)       failed / stopped jobs that no other job uses, moved to Trash/ (Project.delete_job)
  clearing.clear / restore / run_again / empty_trash   any finished job's micrographs / stacks / maps moved to Trash/
                              (the job, its tables and lineage stay; Run again makes them again in place): clearing.py.
                              The measurement gives each job clearable / clear_ok / clear_why / cleared / rerun, and
                              the Trash's entries (trash_entries) for the Disk space page (web/space.js)

Links out of the project (a job's folder or data folder, or data/ or jobs/ as a whole, linked to another disk): nothing
is deleted through one - by Purge, the micrograph quarantine, a clear, Empty Trash (clearing.py) - unless this project
can show it owns the folder the link reaches. A link alone proves nothing: one copied verbatim from another project
(cp -a, rsync -a, catalogdb.copy_project's data copy) points at that project's live folder, and from this project it
looks the same. The proof is a mark in the target, OWNER (.celeris_owner.json: the project's
real root, and for a job's folder / data folder the job's number), written with an exclusive create, so never over
another mark. Who writes it:
  - the project itself, when a job runs through the link (claim_links, from Project.set_status at running / finished)
    and when catalogdb.copy_project copies it - but ONLY while the project is where it was made: project.json's
    real_root (ROOT_KEY, recorded when the project is created, never later) equals its real root now (at_home). A copy
    (cp -a, rsync -a, copy_project: project.json comes along, naming the original's root), a moved project and a
    project made before the record (none: a copy of it would look the same, so the record is not added on open) never
    mark anything by themselves: an unmarked target of the original would otherwise become the copy's on its first job;
  - the user, by the explicit claim (claim_plan / claim_storage; Project.claim_storage, `celeris claim-storage`, the
    Project storage card's "Claim linked folders"): every link of data/, jobs/, data/NNN and jobs/<job> out of the
    project is listed; an unmarked target lying in no other project gets this project's mark, a target whose mark
    names a root this project was recorded at before - while no project is there any more and its parent folder can be reached
    (a moved project) - is marked again only with a confirmation of its own (re_mark, `--re-mark`: a copy whose
    original moved away reads the same), and one marked by another project that exists (or by any other root), or
    reached by the project at a root this project was recorded at before (a copy's original: _shared_with, kept in
    project.json earlier_roots), is refused. An unmarked target of a project recorded elsewhere before is a re-mark
    too (its original may be renamed or offline, where nothing shows that it still uses the folder), refused while
    that place cannot be reached (_reachable). The claim then records the project's real root now; its later jobs
    mark their links themselves only while it has no earlier roots - a copy or a moved project that has claimed
    marks no unmarked folder by itself (claim_links says so in the log), every new link goes through the claim.
    A moved project whose old place cannot be reached for good (moved out of a folder it was alone in, its old disk
    removed) is refused for ever by that test: forget_earlier (the user types the old place) drops it from the
    earlier roots, so its folders are an ordinary mark or a re-mark again.
    The limit: a copy of a project made before the record (no real_root) has no earlier root, so nothing tells it
    from its original - the claim only warns on its plain marks.
A link whose target carries no mark of this project and job - a folder linked by hand after its job had finished,
one made by another program, a copied or moved project's before the claim, one of a legacy project - is not followed:
Empty Trash removes the link itself and leaves the target in place, saying so ("kept on <disk>: ..."); Purge, the
quarantine and clear refuse (link_refusal). Such a folder is claimed first, or deleted by hand. Jobs run on a cluster
node (Project.remote) mark nothing: their links are marked when a job of the project next runs on the dashboard's
machine through them, or by the claim. Links in the Trash (deleted jobs' folders) are not claimed: they are kept
unless marked before they were moved there.

Micrographs (not jobs) are purged by the Best micrographs job's page (bestmics.py), through the functions at the end:
plan_purge (a dry run: which files, how many bytes, what is refused and why), quarantine (moves them, never copies:
a rename into Purged/<tag>/ in the project, or into a .celeris_purged/<tag>/ folder beside a file on another
filesystem; manifest.json + the catalog table `purged`), restore (renames them back) and empty_quarantine (the only
permanent delete). Kinds: micrograph (a MotionCtf job's .mrc), stack (a per-micrograph .mrcs of an Extract / Polish /
Subtract), cache (the dashboard's previews of it), movie (the raw movie, usually outside the project: only when
asked). Refused: links (never followed), files in another project, files of running / queued jobs, files not owned
by this user, read-only folders, and everything on a cluster node (Project.remote). purged_movies() is what the movie
chain (pipeline._run), particle readers (export.job_source) and Polish check.
"""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
from . import pathmap

QUARANTINE = "Purged"         # <root>/Purged/<tag>/: micrographs moved out by a purge (restore / empty: purge_* below)
KINDS = ("micrographs", "particles", "maps", "caches", "logs", "trash", "backups", "other")
CACHE_DIRS = ("Preview", "snapshots", "volumes", "TomoView", "TiltPreview", "stacks_mrc", "CpuDenoised")  # data/NNN/<one of these>: the dashboard's
MIC_TYPES = ("MotionCtf", "TomoMotionCtf")
CLEARED_SIBLING = ".celeris_cleared"   # cleared files beside a data folder on another disk (clearing.py): counted as trash
ACTIVE = ("running", "queued", "waiting")
ENDED = ("failed", "cancelled")

_DIRS: dict = {}               # folder path -> (mtime_ns, {kind: bytes}, files, heavy bytes, [sub-folders])
_DIRS_LOCK = threading.Lock()
_METERS: dict = {}             # project root -> its measurement state
_METERS_LOCK = threading.Lock()


def _kind(parts: tuple, name: str, jtype: str | None, in_data: bool) -> str:
    """The kind of a file: parts = its folder's names below the job / data folder."""
    if parts and parts[0] == CLEARED_SIBLING:
        return "trash"
    if in_data and parts and parts[0] in CACHE_DIRS:
        return "caches"
    if in_data and jtype == "Starred" and parts[:1] == ("export",) and name.endswith(".zip"):
        return "caches"
    if name.endswith(".log"):
        return "logs"
    if name.endswith((".mrcs", ".i8z")) or (in_data and name.endswith(".npy") and "Particles" in parts):
        return "particles"                          # (.npy / .i8z: compact stacks, particlestore - .npy only in Particles/)
    if name.endswith(".mrc"):
        return "micrographs" if in_data and jtype in MIC_TYPES else "maps"
    return "other"


def _walk(top: str, jtype: str | None, in_data: bool, fresh: bool, kind: str | None = None, heavy_ext=()):
    """({kind: bytes}, files, heavy bytes) of everything below top (top itself followed when a link, nothing below
    it). fresh: read every folder again (an active job's). kind: every file counted as this kind (Trash)."""
    out, files, heavy = dict.fromkeys(KINDS, 0), 0, 0
    stack = [(top, ())]
    while stack:
        d, parts = stack.pop()
        try:
            m = os.stat(d).st_mtime_ns
        except OSError:
            continue
        key = (d, jtype, in_data, kind, tuple(heavy_ext))
        with _DIRS_LOCK:
            hit = _DIRS.get(key)
        if hit is None or hit[0] != m or fresh:
            ks, n, hv, subs = dict.fromkeys(KINDS, 0), 0, 0, []
            try:
                with os.scandir(d) as it:
                    for e in it:
                        try:
                            if e.is_symlink():
                                continue                   # not followed: counted where it points, if in the project
                            if e.is_dir():
                                subs.append(e.name)
                                continue
                            sz = e.stat(follow_symlinks=False).st_size
                        except OSError:
                            continue
                        k = kind or _kind(parts, e.name, jtype, in_data)
                        ks[k] += sz
                        n += 1
                        if heavy_ext and k != "caches" and e.name.endswith(tuple(heavy_ext)):
                            hv += sz
            except OSError:
                pass
            hit = (m, ks, n, hv, subs)
            with _DIRS_LOCK:
                _DIRS[key] = hit
        for k, v in hit[1].items():
            out[k] += v
        files += hit[2]
        heavy += hit[3]
        stack.extend((os.path.join(d, s), parts + (s,)) for s in hit[4])
    return out, files, heavy


def _hops(path: str) -> list[str]:
    """path, each path it becomes as its links are followed one at a time, and its real path. A data folder of an
    agent's copy may link into another project whose own entry links on to a second disk: the real path alone lies in
    no project, the hop in between does."""
    p = os.path.abspath(path)
    out = [p]
    for _ in range(40):
        parts = p.split(os.sep)
        for i in range(2, len(parts) + 1):
            pre = os.sep.join(parts[:i])
            if os.path.islink(pre):
                p = os.path.normpath(os.path.join(os.path.dirname(pre), os.readlink(pre), *parts[i:]))
                out.append(p)
                break
        else:
            break
    out.append(os.path.realpath(path))
    return out


def other_project(path: str, root: str) -> str | None:
    """The root of another Celeris project that path lies in (a data folder linked into one), else None - its real
    path or any path on the way there (_hops)."""
    mine = os.path.realpath(root)
    for q in _hops(path):
        p = q
        for _ in range(64):
            if os.path.realpath(p) == mine:
                break
            if os.path.isfile(os.path.join(p, "project.db")):
                return p
            up = os.path.dirname(p)
            if up == p:
                break
            p = up
    return None


OWNER = ".celeris_owner.json"     # in a linked folder's target: which project (and job) made it (module docstring)


def read_owner(folder: str) -> dict:
    """The OWNER mark in folder ({} when none or unreadable)."""
    try:
        with open(os.path.join(folder, OWNER), encoding="utf-8") as fh:
            d = json.load(fh)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _link_job(root: str, link: str):
    """(kind, job number) of a link of the project's tree: ("job", n) for jobs/NNN_... and data/NNN, ("top", None) for
    data/ or jobs/ itself, (None, None) for any other place."""
    rel = os.path.relpath(os.path.abspath(link), os.path.abspath(root)).split(os.sep)
    if len(rel) == 1 and rel[0] in ("data", "jobs"):
        return "top", None
    if len(rel) == 2 and rel[0] == "data" and rel[1].isdigit():
        return "job", int(rel[1])
    if len(rel) == 2 and rel[0] == "jobs" and rel[1].split("_")[0].isdigit():
        return "job", int(rel[1].split("_")[0])
    return None, None


def _out_links(root: str, path: str) -> list[str]:
    """The links between the project root and path (path included) whose real target lies outside the project's
    real folder, outermost first."""
    r_abs, r_real = os.path.abspath(root), os.path.realpath(root)
    p = os.path.abspath(path)
    if not p.startswith(r_abs + os.sep):
        return []
    out, q = [], r_abs
    for part in os.path.relpath(p, r_abs).split(os.sep):
        q = os.path.join(q, part)
        if os.path.islink(q):
            t = os.path.realpath(q)
            if t != r_real and not t.startswith(r_real.rstrip(os.sep) + os.sep):
                out.append(q)
    return out


def owner_refusal(root: str, link: str) -> str:
    """'' when link's target carries this project's OWNER mark (and, for a job's folder / data folder, that job's),
    else why not."""
    t = os.path.realpath(link)
    mk = read_owner(t)
    kind, jid = _link_job(root, link)
    if not mk:
        return (f"{t} carries no mark that this project made it (a link copied from another project looks the same; "
                f"if the folder is this project's: Claim linked folders… on the Project storage card, or celeris "
                f"claim-storage)")
    if mk.get("project") != os.path.realpath(root):
        return (f"{t} was made by another project ({mk.get('project')}; a moved project: Claim linked folders… or "
                f"celeris claim-storage)")
    if kind == "job" and mk.get("job_id") is not None and int(mk["job_id"]) != jid:
        return f"{t} was made by job {mk['job_id']} of this project, not by job {jid}"
    return ""


def link_refusal(prj, path: str) -> str:
    """'' when nothing may stop a delete of path on account of links (no link on the way from the project root leaves
    the project's folder, or each one that does reaches a folder marked as this project's: module docstring); else why
    not, naming the link."""
    for q in _out_links(prj.root, path):
        why = owner_refusal(prj.root, q)
        if why:
            return f"{os.path.relpath(q, prj.root)} links out of the project: {why}"
    return ""


ROOT_KEY = "real_root"            # project.json: the project's real root when it was made (at_home)
EARLIER_KEY = "earlier_roots"     # project.json: roots recorded before the last claim (a copy's original: _shared_with)
FORGOTTEN_KEY = "forgotten_roots"  # project.json: earlier roots the user declared unused (forget_earlier): marks by
#                                   them are re-marks without the reachability test, unmarked targets plain marks


def recorded_root(root: str) -> str | None:
    """The real root project.json recorded when the project was made (None: a project made before the record)."""
    try:
        with open(os.path.join(root, "project.json"), encoding="utf-8") as fh:
            v = (json.load(fh) or {}).get(ROOT_KEY)
        return str(v) if v else None
    except (OSError, ValueError, AttributeError):
        return None


def at_home(root: str) -> bool:
    """The project is where it was made (its recorded real root is its real root now): it marks its links itself."""
    return recorded_root(root) == os.path.realpath(root)


def _earlier_roots(root: str) -> list[str]:
    """Where this project was recorded before (project.json: real_root when it is not the real root now, and
    earlier_roots kept by each claim) - a copy's original among them; a forgotten root (forget_earlier) only while
    a project exists there again (its disk back after a wrong forget)."""
    try:
        with open(os.path.join(root, "project.json"), encoding="utf-8") as fh:
            d = json.load(fh) or {}
    except (OSError, ValueError, AttributeError):
        return []
    here = os.path.realpath(root)
    fg = _forgotten_roots(root, d)
    back = [f for f in fg if os.path.isfile(os.path.join(f, "project.db"))]   # (a wrong forget: the project is
    out = ([str(x) for x in (d.get(EARLIER_KEY) or []) if x] + ([str(d[ROOT_KEY])] if d.get(ROOT_KEY) else [])
           + back)                                                            # there again - an earlier root again)
    gone = set(fg) - set(back)
    return [x for x in dict.fromkeys(out) if x != here and x not in gone]


def _forgotten_roots(root: str, d: dict | None = None) -> list[str]:
    """Earlier roots the user declared unused (forget_earlier)."""
    if d is None:
        try:
            with open(os.path.join(root, "project.json"), encoding="utf-8") as fh:
                d = json.load(fh) or {}
        except (OSError, ValueError, AttributeError):
            return []
    return [str(x) for x in (d.get(FORGOTTEN_KEY) or []) if x]


def _overlap(a: str, b: str) -> bool:
    a, b = a.rstrip(os.sep), b.rstrip(os.sep)
    return a == b or a.startswith(b + os.sep) or b.startswith(a + os.sep)


def _shared_with(root: str, target: str) -> str:
    """The root of an existing project this one was recorded at before (a copy's original: _earlier_roots) that
    reaches target too - its own folder, or a folder one of its links of data/, jobs/, data/NNN, jobs/<job> reaches,
    in it or around it; '' when none. Such a target is never marked by this project, automatically or by the claim:
    the original's files would become deletable from the copy."""
    t = os.path.realpath(target)
    for e in _earlier_roots(root):
        if not os.path.isfile(os.path.join(e, "project.db")):
            continue
        reach = [os.path.realpath(e)] + [os.path.realpath(q) for q in _own_links(e)]
        if any(_overlap(t, r) for r in reach):
            return e
    return ""


def _reachable(place: str) -> bool:
    """Whether the place a project was recorded at can be looked at now: it is not an empty folder, and its parent
    folder exists and is not empty (an unmounted disk's mount point is an empty folder). Stricter than needed for a
    project moved out of a folder it was alone in, or whose old disk was removed: the user then forgets that place
    (forget_earlier), typing it."""
    place = str(place).rstrip(os.sep)
    parent = os.path.dirname(place)
    try:
        if os.path.isdir(place) and not os.listdir(place):
            return False                               # (the place itself an empty folder: it was the mount point)
        return os.path.isdir(parent) and bool(os.listdir(parent))
    except OSError:
        return False


def _record_root(root: str) -> None:
    """project.json's real_root := the real root now (the explicit claim; atomic rewrite); the root recorded before
    goes into earlier_roots (a copy keeps knowing its original: _shared_with)."""
    from . import projectfile                       # (one change at a time, never over a file it could not read)

    def put(d):
        d[EARLIER_KEY] = _earlier_roots(root)
        d[ROOT_KEY] = os.path.realpath(root)
    projectfile.change(root, put)


def _put_owner(root: str, link: str, replace: bool = False) -> bool:
    """Write this project's OWNER mark into link's real target: created exclusively (a hard link of a finished
    temporary file; O_EXCL where hard links are not supported), so a mark another process wrote meanwhile is never
    overwritten; replace: over a mark the caller has checked (the claim's re-mark of a moved project). Whether it
    was written."""
    t = os.path.realpath(link)
    kind, jid = _link_job(root, link)
    body = json.dumps(dict(project=os.path.realpath(root), job_id=jid, link=os.path.relpath(link, root),
                           time=time.time()))
    dst = os.path.join(t, OWNER)
    tmp = os.path.join(t, f"{OWNER}.tmp{os.getpid()}.{threading.get_ident()}")
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(body)
        if replace:
            pathmap.replace(tmp, dst)
            return True
        try:
            os.link(tmp, dst)                          # (fails if dst exists: atomic)
            return True
        except FileExistsError:
            return False
        except OSError:                                # no hard links here: an exclusive create
            try:
                fd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            except FileExistsError:
                return False
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(body)
            return True
    except OSError:
        return False
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


def _write_owner(root: str, link: str) -> bool:
    """Mark link's real target as this project's (OWNER) when it carries no mark yet and lies in no other project.
    Returns whether the target is marked as this project's now."""
    t = os.path.realpath(link)
    if not os.path.isdir(t) or other_project(link, root):
        return False
    if not read_owner(t) and not _earlier_roots(root) and not _forgotten_roots(root) and _put_owner(root, link):
        return True
    return not owner_refusal(root, link)


def _own_links(root: str, job=None) -> list[str]:
    """This project's links out of its folder: data/ and jobs/ as a whole, and job's folder and data folder (None:
    every job's - each entry of data/ and jobs/)."""
    links = [os.path.join(root, "data"), os.path.join(root, "jobs")]
    if job is not None:
        links += [job.path, job.data_path]
    else:
        for sub in ("data", "jobs"):
            d = os.path.join(root, sub)
            try:
                links += [os.path.join(d, n) for n in sorted(os.listdir(d))]
            except OSError:
                pass
    return [q for q in links if os.path.islink(q) and _out_links(root, q)[-1:] == [os.path.abspath(q)]]


def claim_links(root: str, job=None) -> list[str]:
    """Mark as this project's (OWNER) the targets of its links out of its folder that carry no mark (_own_links) -
    only while the project is where it was made (at_home: never a copy, a moved project or one made before the
    record; module docstring) and has neither earlier nor forgotten roots (a forget enables only the explicit
    claim). The targets marked or already this project's. Never raises: a target that cannot be
    marked stays unproven (never deleted through). A project with earlier roots (a copy or a moved project that has
    claimed: project.json earlier_roots) marks no unmarked target by itself - its original may be renamed or
    offline, where _shared_with cannot see it - and says so in the log: the explicit claim decides (re-mark)."""
    out = []
    try:
        if not at_home(root):
            return out
        earlier = _earlier_roots(root) + _forgotten_roots(root)
        skipped = []
        for q in _own_links(root, job):
            if _write_owner(root, q):
                out.append(os.path.realpath(q))
            elif earlier and os.path.isdir(q) and not read_owner(os.path.realpath(q)):
                skipped.append(os.path.relpath(q, root))
        if skipped:                                    # (a copy's original may be renamed or offline now: _write_owner)
            print(f"[storage] {len(skipped)} linked folder(s) not marked as this project's ({', '.join(skipped)}): "
                  f"it was recorded at {', '.join(dict.fromkeys(earlier))} before (a copy or a moved project), so "
                  f"its jobs mark no unmarked folder; nothing is deleted through these links until Claim linked "
                  f"folders… on the Project storage card or celeris claim-storage (an old place that cannot be "
                  f"reached any more: Forget an earlier place… / --forget-earlier PATH first)", flush=True)
    except Exception as e:                             # noqa: BLE001 - a status change never fails over a mark
        print(f"[storage] links of {root} not marked ({type(e).__name__}: {e})", flush=True)
    return out


def forget_earlier(prj, paths, dry: bool = False) -> list[str]:
    """The explicit escape for a moved project whose old place cannot be reached for good (moved out of a folder it
    was alone in, its old disk removed): each of paths - typed by the user, the confirmation that no project uses
    that place any more - leaves the earlier roots (project.json earlier_roots / real_root) for forgotten_roots, so
    the claim offers its folders again: an unmarked one as a plain mark (no earlier root left), one marked by that
    place as a re-mark without the reachability test. Refused: a path that is not one of this project's earlier
    roots (as written in the claim's list), one where a project exists (project.db), and one that can be reached
    (_reachable: a renamed or moved original is seen there - such folders go through the claim's re-mark). Only the
    explicit claim follows: while forgotten_roots is not empty the project's jobs mark no unmarked folder
    (claim_links), and a forgotten place where a project exists again counts as an earlier root again
    (_earlier_roots). dry: the checks only, nothing written. Returns the paths (to be) forgotten."""
    from . import audit
    _not_remote(prj)
    earlier = _earlier_roots(prj.root)
    want = [str(x).rstrip(os.sep) for x in ([paths] if isinstance(paths, str) else (paths or [])) if str(x).strip()]
    if not want:
        raise ValueError("no earlier place given to forget")
    for w in want:
        if w not in [e.rstrip(os.sep) for e in earlier]:
            raise ValueError(f"{w} is not an earlier place of this project (these are: "
                             f"{', '.join(earlier) or 'none'}); type it as listed - nothing was forgotten")
        if os.path.isfile(os.path.join(w, "project.db")):
            raise ValueError(f"a project exists at {w}: its folders are not forgotten (this project may be its copy)")
        if _reachable(w):
            raise ValueError(f"{w} can be reached (its folder above is there and not empty): it is not forgotten - "
                             f"folders marked from there are offered as re-marks by the claim (--re-mark)")
    if dry:
        return want
    from . import projectfile                       # (one change at a time, never over a file it could not read)

    def put(d):
        keep = [e for e in earlier if e.rstrip(os.sep) not in want]
        d[EARLIER_KEY] = [e for e in keep if e != str(d.get(ROOT_KEY) or "")]
        if str(d.get(ROOT_KEY) or "").rstrip(os.sep) in want:
            d[ROOT_KEY] = os.path.realpath(prj.root)
        d[FORGOTTEN_KEY] = list(dict.fromkeys(_forgotten_roots(prj.root, d) + want))
    projectfile.change(prj.root, put)
    audit.record(prj, "data.storage_forgot_root", None, forgot=want, root=os.path.realpath(prj.root))
    return want


def claim_plan(prj) -> dict:
    """What the explicit claim (claim_storage) would do: {folders: [{link, target, job_id, action: mark / re-mark /
    ours / refused, why (a refusal's reason), warn (what a claim of it means), prior (a re-mark: the mark's project,
    None when the target is unmarked), earlier (an unmarked re-mark: the roots it was recorded at)}], to_mark
    (marks), to_remark (re-marks: written only with re_mark), at_home, recorded_root, copy_of (the project at
    recorded_root exists: this one is its copy), note, root}. Nothing is written. A plain mark only for an unmarked
    target of a project never recorded elsewhere (earlier_roots empty); a re-mark (its own confirmation) for a target
    marked by a root this project was recorded at, where no project is now, and for an unmarked target of a project
    recorded elsewhere before (its original may be renamed or offline). Refused: a target another project marked or
    lies in; one the project at a root this project was recorded at before still reaches (_shared_with: a copy never
    claims its original's folders); a re-mark whose old place cannot be reached (_reachable: that project may still
    exist on a disk not mounted)."""
    root = os.path.realpath(prj.root)
    old = recorded_root(prj.root)
    copy_of = old if old and old != root and os.path.isfile(os.path.join(old, "project.db")) else None
    if copy_of:
        note = (f"this project is a copy of {copy_of} (the project there exists): folders that project reaches are "
                f"refused - claiming them would let this project delete that project's files")
    elif old and old != root:
        note = (f"this project was made at {old}, where no project exists now: moved, or a copy of a project that "
                f"has moved away or is offline")
    elif not old:
        note = "this project has no recorded place (made by an earlier version): it marks no linked folder by itself"
    else:
        note = ""
    earlier = _earlier_roots(prj.root)
    forgotten = _forgotten_roots(prj.root)
    escape = ("if no project uses that place any more (this project was moved from it), forget it: Forget an "
              "earlier place… on the Project storage card, celeris claim-storage --forget-earlier PATH")
    rows = []
    for q in _own_links(prj.root):
        t = os.path.realpath(q)
        kind, jid = _link_job(prj.root, q)
        r = dict(link=os.path.relpath(q, prj.root), target=t, job_id=jid, action="refused", why="", warn="",
                 prior=None)
        mk = read_owner(t) if os.path.isdir(t) else {}
        mp = mk.get("project")
        shared = _shared_with(prj.root, t) if os.path.isdir(t) else ""
        if not os.path.isdir(t):
            r["why"] = "its target is gone or no folder"
        elif other_project(q, prj.root):
            r["why"] = f"inside another project ({other_project(q, prj.root)})"
        elif mp == root:
            if kind == "job" and mk.get("job_id") is not None and int(mk["job_id"]) != jid:
                r["why"] = f"marked as job {mk['job_id']}'s of this project, not job {jid}'s"
            else:
                r["action"] = "ours"
        elif shared:
            r["why"] = (f"this project is a copy of {shared}, which reaches this folder too: claiming it would let "
                        f"this project delete that project's files")
        elif not mk and earlier:                       # unmarked, and this project was recorded elsewhere before: a
            gone = [e for e in earlier if not os.path.isfile(os.path.join(e, "project.db"))]   # copy's original may
            off = [e for e in gone if not _reachable(e)]      # be renamed or offline - a re-mark's question
            r["earlier"] = earlier
            if off:
                r["why"] = (f"this project was recorded at {', '.join(off)}, which cannot be reached now (a disk "
                            f"offline?): if this is a copy, the project there may still use this folder; {escape}")
            else:
                r["action"] = "re-mark"
                r["warn"] = (f"no mark; this project was recorded at {', '.join(earlier)} before; if it is a copy "
                             f"of a project made there (moved away since), claiming lets this project delete its files")
        elif not mk:
            r["action"] = "mark"
            if not old:
                r["warn"] = ("this project has no recorded place: if it is a copy of another project, claiming lets "
                             "this project delete that project's files (a copy of a project made before the record "
                             "cannot be told from its original)")
        elif os.path.isfile(os.path.join(str(mp), "project.db")):
            r["why"] = f"marked by the project at {mp}, which exists"
        elif mp in earlier:                            # (a place this project was recorded at, no project there now)
            r["prior"] = mp
            if not _reachable(mp):
                r["why"] = (f"marked by the project at {mp}, which cannot be reached (it or its parent folder is "
                            f"missing or empty: a disk offline?): that project may still exist, so it is not marked "
                            f"again; {escape}")
            else:
                r["action"] = "re-mark"                # (this project's mark from before it moved - or its original's)
                r["warn"] = (f"marked by the project at {mp}, where this project was made; if it is a copy of that "
                             f"project, claiming lets this project delete its files")
        elif mp in forgotten:                          # (a place the user declared unused: forget_earlier)
            r["prior"] = mp
            r["action"] = "re-mark"
            r["warn"] = (f"marked by the project at {mp}, a place this project was recorded at and the user forgot "
                         f"(no project uses it any more)")
        else:
            r["why"] = f"marked by a project at {mp} (gone), not this project's recorded place"
        rows.append(r)
    return dict(folders=rows, to_mark=sum(r["action"] == "mark" for r in rows),
                to_remark=sum(r["action"] == "re-mark" for r in rows), at_home=old == root, recorded_root=old,
                earlier_roots=earlier, forgotten_roots=forgotten,
                copy_of=copy_of, note=note, root=root)


def claim_storage(prj, confirm, re_mark: bool = False) -> dict:
    """The explicit claim (module docstring): marks claim_plan's "mark" targets as this project's - and its
    "re-mark" ones only with re_mark (a confirmation of its own: a moved project's, or a copy's whose original
    moved) - and records its real root now (project.json real_root: later jobs mark their links themselves; the
    root recorded before is kept in earlier_roots). confirm: the number of folders to be written as shown (to_mark,
    plus to_remark with re_mark) - another number now refuses everything. Returns the plan with done / failed /
    skipped per folder."""
    from . import audit
    _not_remote(prj)
    p = claim_plan(prj)
    n = p["to_mark"] + (p["to_remark"] if re_mark else 0)
    if not _confirmed(confirm, n):
        raise ValueError(f"{n} linked folders to mark now, not {confirm}: look at the list again (nothing was "
                         f"marked)")
    done, failed, skipped = [], [], []
    for r in p["folders"]:
        if r["action"] == "re-mark" and not re_mark:
            skipped.append(r["target"])
            continue
        if r["action"] not in ("mark", "re-mark"):
            continue
        q = os.path.join(prj.root, r["link"])
        now = read_owner(r["target"]).get("project")
        if r["action"] == "re-mark" and now != r["prior"]:
            ok = False                                 # (changed since the plan)
        else:                                          # (over the old mark checked here; an unmarked one: exclusively)
            ok = _put_owner(prj.root, q, replace=r["action"] == "re-mark" and r["prior"] is not None)
        (done if ok else failed).append(r["target"])
    _record_root(prj.root)
    audit.record(prj, "data.storage_claimed", None, marked=done, failed=failed, skipped=skipped,
                 refused=[r["target"] for r in p["folders"] if r["action"] == "refused"],
                 old_root=p["recorded_root"], root=p["root"])
    return dict(p, done=done, failed=failed, skipped=skipped)


def cli(argv) -> int:
    """celeris claim-storage PROJECT [--forget-earlier PATH] [--yes] [--re-mark]: the explicit claim (claim_plan, then claim_storage with --yes)."""
    import argparse
    ap = argparse.ArgumentParser(prog="celeris claim-storage",
                                 description="List a project's folders on other disks (links of data/, jobs/, data/NNN, "
                                             "jobs/<job>) and, with --yes, mark them as this project's, so that Purge, "
                                             "clear and Empty Trash may delete through the links. Folders another "
                                             "existing project marked are refused.")
    ap.add_argument("project", help="the project folder")
    ap.add_argument("--yes", action="store_true", help="mark them (without it: the list only)")
    ap.add_argument("--forget-earlier", action="append", default=[], metavar="PATH",
                    help="first forget this earlier place of the project (typed exactly as listed: the confirmation "
                         "that no project uses it any more - a project moved out of a folder it was alone in, or "
                         "whose old disk was removed); may be given more than once")
    ap.add_argument("--re-mark", action="store_true",
                    help="also mark again the folders whose mark names this project's old place (a moved project; "
                         "a copy whose original moved looks the same: its files would become deletable from here)")
    a = ap.parse_args(argv)
    from .project import Project
    prj = Project(a.project)
    if a.forget_earlier and not a.yes:                 # (list only: nothing written without --yes)
        print(f"would forget {', '.join(forget_earlier(prj, a.forget_earlier, dry=True))} (run again with --yes; "
              f"the list below is before it)")
    elif a.forget_earlier:
        print(f"forgot {', '.join(forget_earlier(prj, a.forget_earlier))}")
    p = claim_plan(prj)
    if p["note"]:
        print(p["note"])
    for r in p["folders"]:
        print(f"{r['action']:8s} {r['link']} -> {r['target']}" + (f"  ({r['why']})" if r["why"] else "")
              + (f"  [{r['warn']}]" if r["warn"] else ""))
    if not p["folders"]:
        print("no links out of the project")
    if not a.yes:
        print(f"{p['to_mark']} to mark, {p['to_remark']} to mark again; run again with --yes to mark them"
              + (" (and --re-mark for the ones to mark again)" if p["to_remark"] else ""))
        return 0
    out = claim_storage(prj, p["to_mark"] + (p["to_remark"] if a.re_mark else 0), re_mark=a.re_mark)
    print(f"marked {len(out['done'])}, failed {len(out['failed'])}"
          + (f", not marked again {len(out['skipped'])} (--re-mark)" if out["skipped"] else "")
          + "; this project's links are now marked by its jobs")
    return 1 if out["failed"] else 0


def _link(path: str, what: str, root: str):
    if not os.path.islink(path):
        return None
    return dict(what=what, target=os.path.realpath(path), other_project=other_project(path, root))


def _measure(prj, st: dict):
    from .project import HEAVY, REBUILDABLE
    rows = prj.jobs()
    rows = rows[rows["status"] != "deleted"]
    st.update(total=len(rows) + 2, done=0, bytes=0)
    deps: dict = {}
    import json
    for r in rows.itertuples():
        for i in json.loads(r.inputs):
            deps.setdefault(int(i), []).append(r.name)
    jobs, kinds, files = [], dict.fromkeys(KINDS, 0), 0
    seen = set()
    from . import clearing
    busy, imported_ids = _busy_jobs(rows), _imported_jobs(rows)
    linked = clearing.linked_into(prj, rows)
    from .ctfrefit import read_by, readers
    refits = readers(prj)                         # CTF refits reading a MotionCtf job's micrographs in place
    for r in rows.itertuples():
        j = prj.job(int(r.id))
        active = r.status in ACTIVE
        a, na, _ = _walk(j.path, j.type, False, active)
        b, nb, hv = _walk(j.data_path, j.type, True, active, heavy_ext=HEAVY.get(j.type, ()))
        seen.update((os.path.basename(j.path), os.path.basename(j.data_path)))
        ks = {k: a[k] + b[k] for k in KINDS}
        total = sum(ks.values())
        imported = bool(j.params.get("imported"))
        read = not active and int(r.id) in busy      # a running / queued job reads its files (Project.purge refuses)
        purge_ok = j.type in REBUILDABLE and not imported and not j.params.get("purged") and not active and not read \
            and hv > 0
        refit_why = read_by(prj, j, "purged", refits) if purge_ok and j.type == "MotionCtf" else None
        purge_ok = purge_ok and not refit_why         # (CTF refits read its micrographs in place: Project.purge refuses)
        why = "" if purge_ok else refit_why if refit_why else ("purged already" if j.params.get("purged") else "imported: its files would not come back" if imported
                                   else "running or queued" if active else "nothing to purge" if j.type in REBUILDABLE and not hv
                                   else "a running or queued job reads its files" if read and j.type in REBUILDABLE
                                   else "rebuild could not make its files again" if hv
                                   else "only MotionCtf and Extract jobs are purged")
        free = None                                  # a running chain's micrographs: freed one by one (micfree.py)
        if j.type == "MotionCtf" and not imported:
            from . import micfree
            try:
                free = micfree.summary(prj, j) if (active or read) and hv > 0 else \
                    dict(n=0, bytes=0, why={}, refused="", freed=micfree.freed_counts(prj, j), readers=[], blocked_by=[])
            except Exception as e:                   # noqa: BLE001 - shown on the card, the measurement goes on
                free = dict(n=0, bytes=0, why={f"not looked at: {type(e).__name__}: {e}": 1}, refused="",
                            freed=dict(n=0, bytes=0, rebuild=0), readers=[], blocked_by=[])
            if free["n"] and (active or read):
                why += ": free its micrographs already picked and extracted instead"
        links = [x for x in (_link(j.path, "job folder", prj.root), _link(j.data_path, "data folder", prj.root)) if x]
        used = deps.get(int(r.id), [])
        clearable = a["maps"] + a["micrographs"] + b["micrographs"] + b["particles"] + b["maps"]   # (clearing.files_of)
        cwhy = clearing.why_not(prj, j, busy, imported_ids, clearable, linked, refits)
        cl = clearing.info(j)
        jobs.append(dict(id=int(r.id), name=r.name, type=r.type, label=r.label, status=r.status, bytes=total, kinds=ks,
                         files=na + nb, heavy=hv, purgeable=hv if purge_ok else 0, purge_ok=purge_ok, purge_why=why,
                         purged=bool(j.params.get("purged")), used_by=used, links=links, caches=ks["caches"],
                         deletable=r.status in ENDED and not used, updated=float(r.updated), created=float(r.created),
                         clearable=0 if cwhy else clearable, clear_ok=not cwhy, clear_why=cwhy,
                         cleared=dict(bytes=cl.get("bytes", 0), kinds=cl.get("kinds", {}), time=cl.get("time"),
                                      held=bool(cl.get("trash")) and not cl.get("deleted")) if cl else None,
                         clear_state=clearing.state(j), rerun=clearing.rerun_kind(prj, j, used), free=free))
        for k in KINDS:
            kinds[k] += ks[k]
        files += na + nb
        st["done"] += 1
        st["bytes"] += total
    # the rest of the project's folder: Trash, the catalog, models, reports, folders of no job
    tr, nt, _ = _walk(os.path.join(prj.root, "Trash"), None, False, False, kind="trash")
    pq, npq, _ = _walk(os.path.join(prj.root, QUARANTINE), None, False, False, kind="trash")   # purged micrographs
    tr = {k: tr[k] + pq[k] for k in KINDS}
    nt += npq
    from .catalogdb import BACKUPS                  # the catalog's backups (and damaged catalogs set aside)
    bk, nbk, _ = _walk(os.path.join(prj.root, BACKUPS), None, False, False, kind="backups")
    tr = {k: tr[k] + bk[k] for k in KINDS}
    nt += nbk
    st["done"] += 1
    rest = dict.fromkeys(KINDS, 0)
    try:
        top = list(os.scandir(prj.root))
    except OSError:
        top = []
    for e in top:
        if e.name in ("Trash", QUARANTINE, "backups"):
            continue
        try:
            if e.is_symlink():
                continue
            if e.name in ("jobs", "data") and e.is_dir():
                for s in os.scandir(e.path):
                    if s.name not in seen and not s.is_symlink():
                        o, n, _ = (_walk(s.path, None, e.name == "data", False) if s.is_dir()
                                   else ({**dict.fromkeys(KINDS, 0), "other": s.stat(follow_symlinks=False).st_size}, 1, 0))
                        for k in KINDS:
                            rest[k] += o[k]
                        files += n
                continue
            if e.is_dir():
                o, n, _ = _walk(e.path, None, False, False)
            else:
                o, n = {**dict.fromkeys(KINDS, 0), "other": e.stat(follow_symlinks=False).st_size}, 1
        except OSError:
            continue
        for k in KINDS:
            rest[k] += o[k]
        files += n
    st["done"] += 1
    for k in KINDS:
        kinds[k] += tr[k] + rest[k]
    files += nt
    try:
        du = shutil.disk_usage(prj.root)
        disk = dict(total=du.total, free=du.free, used=du.used)
    except OSError:
        disk = None
    jobs.sort(key=lambda x: -x["bytes"])
    try:
        trash_list = clearing.trash_entries(prj)
    except OSError:
        trash_list = []
    return dict(root=prj.root, total=sum(kinds.values()), files=files, kinds=kinds, trash=tr["trash"],
                freeable=sum((x["free"] or {}).get("bytes", 0) for x in jobs),
                trash_entries=trash_list, clearable=sum(x["clearable"] for x in jobs),
                backups=tr["backups"],
                outside_jobs=sum(rest.values()), disk=disk, jobs=jobs, measured=time.time(),
                linked=[dict(job=x["name"], **ln) for x in jobs for ln in x["links"]],
                at_home=at_home(prj.root), earlier_roots=_earlier_roots(prj.root))


def state(root: str) -> dict:
    """The measurement of a project: status idle / measuring / done / failed, progress (done of total jobs, bytes
    so far), the last result (kept while a new one is measured), and op: the clean-up running or last run (op_state).
    Never walks anything."""
    with _METERS_LOCK:
        st = _METERS.get(os.path.abspath(root))
        out = dict(status="idle", result=None) if st is None else {k: v for k, v in st.items() if k != "thread"}
    out["op"] = op_state(root)
    return out


def state_status(root: str) -> str:
    with _METERS_LOCK:
        st = _METERS.get(os.path.abspath(root))
        return st.get("status", "idle") if st else "idle"


def measure(prj, wait: bool = False) -> dict:
    """Measure on a thread (one per project at a time; asked again while it runs: that one). wait: until done."""
    root = os.path.abspath(prj.root)
    with _METERS_LOCK:
        st = _METERS.setdefault(root, dict(status="idle", result=None))
        th = st.get("thread")
        if not (th and th.is_alive()):
            st.update(status="measuring", started=time.time(), done=0, total=0, bytes=0, error="")

            def run():
                try:
                    res = _measure(prj, st)
                    with _METERS_LOCK:
                        st.update(status="done", result=res, finished=time.time())
                except Exception as e:                 # noqa: BLE001 - shown on the page
                    with _METERS_LOCK:
                        st.update(status="failed", error=f"{type(e).__name__}: {e}", finished=time.time())
            th = st["thread"] = threading.Thread(target=run, daemon=True, name="storage-measure")
            th.start()
    if wait:
        th.join()
    return state(root)


def _job(prj, ref):
    try:
        return prj.job(ref)
    except (KeyError, ValueError):
        raise ValueError(f"no job {ref}")


def _inner_links(path: str) -> list[str]:
    """Folders below path that are symbolic links (a purge's glob would follow them)."""
    out = []
    for dp, dns, _ in os.walk(path):
        out += [os.path.join(dp, d) for d in dns if os.path.islink(os.path.join(dp, d))]
    return out


def purge(prj, jobs: list, op=None) -> list[dict]:
    """Project.purge of each job: {job, freed (bytes)} or {job, error}. Refused besides Project.purge's own rules:
    a data folder in another project, or holding links to other folders. op: an _Op the progress goes to."""
    op = op or _Op()
    out = []
    plans = {}
    for ref in jobs:                                 # the totals first (files and bytes of every job asked for)
        try:
            j = _job(prj, ref)
            plans[str(ref)] = prj.purge_files(j)
        except (ValueError, KeyError, OSError):
            plans[str(ref)] = []
    op.totals(jobs=len(jobs), files=sum(len(p) for p in plans.values()), nbytes=sum(s for p in plans.values() for _, s in p))
    for ref in jobs:
        name = str(ref)
        plan = plans[str(ref)]
        done0 = op.mark()
        try:
            j = _job(prj, ref)
            name = j.name
            op.at(j.name)
            if other_project(j.data_path, prj.root):
                raise ValueError(f"its data folder is in another project ({other_project(j.data_path, prj.root)}): not touched")
            if _inner_links(j.data_path):
                raise ValueError("its data folder holds links to other folders: purge it by hand")
            out.append(dict(job=j.name, freed=int(round(prj.purge(j, progress=op.file) * 1e9))))
        except (ValueError, KeyError, OSError) as e:
            out.append(dict(job=name, error=str(e)))
            op.error(name, str(e))
            op.untold(len(plan), sum(s for _, s in plan), done0)
        op.job_done()
    return out


def cache_dirs(prj, j) -> list[str]:
    d = j.data_path
    return [os.path.join(d, c) for c in CACHE_DIRS if os.path.isdir(os.path.join(d, c))]


def _cache_files(j) -> list[tuple[str, int]]:
    """(path, bytes) of a job's cache files: its cache folders (CACHE_DIRS, a folder that is a link left alone, links
    inside not followed) and a Starred job's zips."""
    out = []
    for t in cache_dirs(None, j):
        if os.path.islink(t):
            continue
        for dp, dns, fs in os.walk(t):
            dns[:] = [x for x in dns if not os.path.islink(os.path.join(dp, x))]
            for f in fs:
                p = os.path.join(dp, f)
                if os.path.islink(p):
                    continue
                try:
                    out.append((p, os.lstat(p).st_size))
                except OSError:
                    pass
    ex = os.path.join(j.data_path, "export")
    if j.type == "Starred" and os.path.isdir(ex) and not os.path.islink(ex):
        for f in os.listdir(ex):
            p = os.path.join(ex, f)
            if f.endswith(".zip") and os.path.isfile(p) and not os.path.islink(p):
                try:
                    out.append((p, os.lstat(p).st_size))
                except OSError:
                    pass
    return out


def clear_caches(prj, jobs: list | None = None, op=None) -> dict:
    """Remove the dashboard's cache files of these jobs (None: every job's), not of active jobs, not through a
    folder in another project, never following links. {files, bytes, skipped: [{job, why}]}. op: an _Op the progress
    goes to (the files of every job are listed first: the totals)."""
    op = op or _Op()
    rows = prj.jobs()
    want = None if jobs is None else {_job(prj, x).id for x in jobs}
    n = b = 0
    skipped = []
    todo = []
    for r in rows.itertuples():
        if r.status == "deleted" or (want is not None and int(r.id) not in want):
            continue
        j = prj.job(int(r.id))
        if r.status in ACTIVE:
            skipped.append(dict(job=r.name, why="running or queued"))
            continue
        if other_project(j.data_path, prj.root):
            skipped.append(dict(job=r.name, why="its data folder is in another project"))
            continue
        if why := link_refusal(prj, j.data_path):   # (a copied project: the caches behind the link are the original's)
            skipped.append(dict(job=r.name, why=why))
            continue
        fs = _cache_files(j)
        if fs:
            todo.append((j, fs))
    op.totals(jobs=len(todo), files=sum(len(f) for _, f in todo), nbytes=sum(s for _, f in todo for _, s in f))
    for j, fs in todo:
        op.at(j.name)
        for p, sz in fs:
            try:
                os.remove(p)
                n += 1
                b += sz
                op.file(p, sz)
            except FileNotFoundError:                # (gone meanwhile: a page's cache rewritten, nothing to free)
                op.untold(1, sz)
            except OSError as e:
                op.untold(1, sz)
                op.error(j.name, f"{os.path.relpath(p, prj.root)}: {e.strerror or e}")
        op.job_done()
    from . import audit
    audit.record(prj, "data.caches_cleared", None, jobs="all" if want is None else sorted(want), files=n, bytes=b,
                 skipped=skipped)
    return dict(files=n, bytes=b, skipped=skipped)


def delete(prj, jobs: list, op=None, sizes: dict | None = None) -> list[dict]:
    """Move failed / stopped jobs that no other job uses to Trash/ (Project.delete_job, never removed): {job, trash}
    or {job, error}. op: an _Op the progress goes to (per job; sizes {job id: bytes} from the last measurement)."""
    op = op or _Op()
    sizes = sizes or {}
    out = []
    op.totals(jobs=len(jobs), files=0, nbytes=sum(sizes.get(_safe_id(prj, r), 0) for r in jobs))
    for ref in jobs:
        nb = 0
        try:
            j = _job(prj, ref)
            nb = sizes.get(j.id, 0)
            op.at(j.name)
            if j.status not in ENDED:
                raise ValueError(f"{j.name} is {j.status}: only failed or stopped jobs are deleted here")
            deps = prj.dependents(j)
            if deps:
                raise ValueError(f"{j.name} is an input of {', '.join(deps)}")
            out.append(dict(job=j.name, trash=prj.rel(prj.delete_job(j))))
            op.file(j.path, nb, count=False)
        except (ValueError, KeyError, OSError) as e:
            out.append(dict(job=str(ref), error=str(e)))
            op.error(str(ref), str(e))
            op.untold(0, nb)
        op.job_done()
    return out


def _safe_id(prj, ref):
    try:
        return prj.job(ref).id
    except (KeyError, ValueError):
        return None


# ----------------------------------------------------------------------------- clean-ups on a thread, with progress
# The card's Purge, Clear dashboard caches and Move to Trash run as an operation of the project on a thread of its own
# (start_op; one at a time per project, as a measurement), so a click answers at once and the card shows where the
# work is: the job, files and bytes done of the totals (listed first), the file or folder at hand, refusals and errors.
# GET /api/project/storage gives it with the measurement (state()["op"]): a page opened or reloaded while it runs shows
# it going on. The sizes are measured again when it ends. Every rule of purge / clear_caches / delete holds as before:
# the operation calls them.
OP_KINDS = {"purge": "purging", "caches": "clearing the dashboard's caches", "delete": "moving jobs to Trash"}
_OPS: dict = {}               # project root -> its operation's state (the running one, else the last)
_OPS_LOCK = threading.Lock()
OP_ERRORS = 50                # errors kept in the state (the count goes on)


class OpBusy(ValueError):
    """Another clean-up of this project is running (one at a time)."""


class _Op:
    """Progress of one operation: a dict (shared with state()) updated under _OPS_LOCK; a bare _Op() keeps it to
    itself (the functions called without one)."""

    def __init__(self, st: dict | None = None, root: str = ""):
        self.st = st if st is not None else {}
        self.root = root
        self._t = 0.0

    def _set(self, **kw):
        with _OPS_LOCK:
            self.st.update(kw)

    def totals(self, jobs: int, files: int, nbytes: int):
        self._set(jobs_total=jobs, files_total=files, bytes_total=nbytes)

    def at(self, job: str):
        self._set(job=job, current="")

    def file(self, path: str, nbytes: int, count: bool = True):
        with _OPS_LOCK:
            s = self.st
            s["files_done"] = s.get("files_done", 0) + (1 if count else 0)
            s["bytes_done"] = s.get("bytes_done", 0) + int(nbytes)
            now = time.monotonic()
            if now - self._t > 0.2 or not count:        # (the name at most 5 times a second: a poll reads one)
                self._t = now
                s["current"] = os.path.relpath(path, self.root) if self.root else path

    def mark(self) -> tuple[int, int]:
        """(files, bytes) done so far: untold's since for a job that may be refused part-way."""
        with _OPS_LOCK:
            return self.st.get("files_done", 0), self.st.get("bytes_done", 0)

    def untold(self, files: int, nbytes: int, since: tuple | None = None):
        """Files and bytes of the totals that will not be done (a job refused, a file gone): out of the totals, so
        the bar ends full. since: mark() before the job began (what it did before it was refused stays done)."""
        with _OPS_LOCK:
            s = self.st
            f0, b0 = since if since is not None else (s.get("files_done", 0), s.get("bytes_done", 0))
            did_f, did_b = s.get("files_done", 0) - f0, s.get("bytes_done", 0) - b0
            s["files_total"] = max(s.get("files_done", 0), s.get("files_total", 0) - max(0, files - did_f))
            s["bytes_total"] = max(s.get("bytes_done", 0), s.get("bytes_total", 0) - max(0, nbytes - did_b))

    def error(self, job: str, msg: str):
        with _OPS_LOCK:
            s = self.st
            s["n_errors"] = s.get("n_errors", 0) + 1
            if len(s.setdefault("errors", [])) < OP_ERRORS:
                s["errors"].append(dict(job=job, error=msg))

    def job_done(self):
        with _OPS_LOCK:
            self.st["jobs_done"] = self.st.get("jobs_done", 0) + 1


def op_state(root: str) -> dict | None:
    """The project's clean-up running or last run (None: none since the dashboard started): kind, status running /
    done / failed, started / finished, jobs_done / jobs_total, files_done / files_total, bytes_done / bytes_total, job
    and current (the job and the file or folder at hand), errors (the first OP_ERRORS; n_errors all), result (as the
    synchronous call returns it), measuring (the measurement after it is running)."""
    with _OPS_LOCK:
        st = _OPS.get(os.path.abspath(root))
        if st is None:
            return None
        out = {k: (list(v) if isinstance(v, list) else v) for k, v in st.items() if k != "thread"}
    if out.get("status") == "done":
        out["measuring"] = state_status(root) == "measuring"
    return out


def ops_running() -> int:
    """Clean-ups running now in this process (a dashboard update's restart waits for them: webapp _update_drain)."""
    with _OPS_LOCK:
        return sum(1 for st in _OPS.values() if st.get("thread") is not None and st["thread"].is_alive())


def _last_sizes(root: str) -> dict:
    with _METERS_LOCK:
        res = (_METERS.get(os.path.abspath(root)) or {}).get("result") or {}
    return {x["id"]: x["bytes"] for x in res.get("jobs") or []}


def start_op(prj, kind: str, jobs: list | None, wait: bool = False, on_end=None) -> dict:
    """Run a clean-up (kind purge / caches / delete; jobs as purge / clear_caches / delete take them) on a thread of
    its own; OpBusy while another one of this project runs. Then the sizes are measured again (after a measurement
    already running ends). wait: until the clean-up has ended (the measurement goes on). on_end(): called when it has
    ended (the dashboard's job list woken). Returns op_state."""
    if kind not in OP_KINDS:
        raise ValueError(f"kind: one of {', '.join(OP_KINDS)}")
    root = os.path.abspath(prj.root)
    with _OPS_LOCK:
        old = _OPS.get(root)
        if old is not None and old.get("thread") is not None and old["thread"].is_alive():
            raise OpBusy(f"another clean-up of this project is running ({OP_KINDS[old['kind']]}, "
                         f"{old.get('jobs_done', 0)} of {old.get('jobs_total', '?')} jobs): wait for it to end")
        st = dict(id=f"{int(time.time() * 1000):x}", kind=kind, what=OP_KINDS[kind], status="running",
                  started=time.time(), finished=None, jobs_total=len(jobs) if jobs is not None else 0, jobs_done=0,
                  files_total=0, files_done=0, bytes_total=0, bytes_done=0, job="", current="", errors=[], n_errors=0,
                  result=None, error="", jobs=None if jobs is None else [str(x) for x in jobs])
        _OPS[root] = st
    op = _Op(st, root)
    sizes = _last_sizes(root) if kind == "delete" else None

    def run():
        try:
            if kind == "purge":
                rs = purge(prj, jobs, op=op)
                res = dict(results=rs, freed=sum(x.get("freed", 0) for x in rs))
            elif kind == "caches":
                res = clear_caches(prj, jobs, op=op)
            else:
                res = dict(results=delete(prj, jobs, op=op, sizes=sizes))
            with _OPS_LOCK:
                st.update(status="done", result=res, finished=time.time(), current="")
        except Exception as e:                       # noqa: BLE001 - shown on the card
            with _OPS_LOCK:
                st.update(status="failed", error=f"{type(e).__name__}: {e}", finished=time.time(), current="")
        if on_end is not None:
            try:
                on_end()
            except Exception:                        # noqa: BLE001
                pass
        try:                                         # the sizes again, after a measurement already running ends
            with _METERS_LOCK:
                th0 = (_METERS.get(root) or {}).get("thread")
            if th0 is not None and th0.is_alive():
                th0.join()
            measure(prj)
        except Exception:                            # noqa: BLE001 - the card's Measure again
            pass
    th = threading.Thread(target=run, daemon=True, name=f"storage-{kind}")
    with _OPS_LOCK:
        st["thread"] = th
    th.start()
    if wait:
        th.join()
    return op_state(root)


# ------------------------------------------------------------------------------------------- purging micrographs
PURGE_KINDS = ("micrograph", "stack", "cache", "movie")    # what one micrograph has on disk (movie: only when asked)
PURGED_STATES = ("quarantined", "deleted")                  # rows of the table `purged` that make a micrograph purged
_SIBLING = ".celeris_purged"                                # quarantine beside a file on another filesystem
_COLS = ("movie_id", "kind", "path", "held", "bytes", "mtime", "fingerprint", "job_id", "tag", "state", "time")


def _under(path: str, root: str) -> bool:
    r = os.path.realpath(root)
    p = os.path.realpath(path)
    return p == r or p.startswith(r + os.sep)


def purged_rows(prj, tag: str | None = None, states=PURGED_STATES) -> list[dict]:
    """The catalog's purge records (all, or of one quarantine tag) in these states (None: every state)."""
    w, a = [], []
    if tag is not None:
        w.append("tag=?")
        a.append(tag)
    if states:
        w.append(f"state IN ({','.join('?' * len(states))})")
        a += list(states)
    with prj._db() as c:
        rows = c.execute(f"SELECT {', '.join(_COLS)} FROM purged" + (" WHERE " + " AND ".join(w) if w else ""), a).fetchall()
    return [dict(zip(_COLS, r)) for r in rows]


def purged_movies(prj, kinds=None) -> dict:
    """{movie id: quarantine tag} of the micrographs purged (moved to a quarantine or deleted, not restored); kinds:
    only purges that took files of these kinds (movie, micrograph, stack, cache)."""
    try:
        rows = purged_rows(prj)
    except Exception:                                  # noqa: BLE001 - a catalog without the table (an old reader)
        return {}
    return {int(r["movie_id"]): r["tag"] for r in rows if kinds is None or r["kind"] in kinds or r["kind"] == "none"}


def _parents(path: str, root: str) -> list[str]:
    """The folders between the project root and path (a linked data folder is one of them)."""
    out, p = [], os.path.dirname(os.path.abspath(path))
    r = os.path.abspath(root)
    while p.startswith(r + os.sep):
        out.append(p)
        p = os.path.dirname(p)
    return out


def _why_not(prj, path: str, kind: str, active: bool, held: set) -> str:
    """Why this file must not be moved ('' when it may)."""
    if os.path.realpath(path) in held:
        return "purged already"
    if not os.path.lexists(path):
        return "gone already"
    if os.path.islink(path):
        return "a link: not followed"
    if any(os.path.islink(d) and other_project(d, prj.root) for d in _parents(path, prj.root)) \
            or other_project(path, prj.root):
        return "in another project"
    if link_refusal(prj, path):
        return "behind a link to a folder this project cannot show is its own"
    if active:
        return "its job, or a job reading it, is running or queued"
    if kind != "movie" and not os.path.abspath(path).startswith(os.path.abspath(prj.root) + os.sep):
        return "outside the project"           # (a data folder linked to another disk is the project's own)
    try:
        st = os.stat(path)
    except OSError as e:
        return f"cannot be read ({e.strerror})"
    if hasattr(os, "getuid") and st.st_uid != os.getuid():
        return "not yours (another user owns it)"
    d = os.path.dirname(os.path.abspath(path))
    try:
        if os.statvfs(d).f_flag & getattr(os, "ST_RDONLY", 1):
            return "on a read-only file system"
    except (OSError, AttributeError):
        pass
    if not os.access(d, os.W_OK | os.X_OK):
        return "its folder is not writable"
    if kind == "movie" and hasattr(os, "getuid"):
        try:
            if os.stat(d).st_uid != os.getuid():
                return "in a shared folder you do not own"
        except OSError:
            return "its folder cannot be read"
    return ""


def _busy_jobs(rows, exclude=()) -> set:
    """Jobs that are running / queued / waiting, and every job they read from (their inputs, transitively): a running
    Refine3D reads the stacks of a finished Extract, so those must not move either."""
    import json as _json
    inputs = {}
    for i, inp in zip(rows["id"].astype(int), rows["inputs"]):
        try:
            inputs[int(i)] = [int(x) for x in (_json.loads(inp) if isinstance(inp, str) else inp or [])]
        except (TypeError, ValueError):
            inputs[int(i)] = []
    todo = [int(i) for i, st in zip(rows["id"].astype(int), rows["status"]) if st in ACTIVE and int(i) not in exclude]
    busy = set()
    while todo:
        j = todo.pop()
        if j not in busy:
            busy.add(j)
            todo += inputs.get(j, [])
    return busy


def _imported_jobs(rows) -> set:
    """Jobs whose files another program made: imported ones (params imported), and the import jobs that registered
    another program's micrographs as movies (ImportParticles, ImportMicrographs)."""
    import json as _json
    out = set()
    for i, t, prm in zip(rows["id"].astype(int), rows["type"], rows["params"]):
        try:
            imp = bool((_json.loads(prm) if isinstance(prm, str) else prm or {}).get("imported"))
        except (TypeError, ValueError, AttributeError):
            imp = False
        if imp or t in ("ImportParticles", "ImportMicrographs"):
            out.add(int(i))
    return out


def micrograph_files(prj, movie_ids, kinds=("micrograph", "stack", "cache"), by: int = 0) -> list[dict]:
    """Every file these micrographs have in the catalog's jobs (their raw movies too when "movie" is in kinds):
    {movie_id, stem, kind, job, job_id, path (absolute), bytes, why}; why = '' when it may be moved, else why not.
    by: the job doing the purge (a Best micrographs job reads these files itself: not a reason to keep them)."""
    ids = sorted({int(m) for m in movie_ids})
    if not ids:
        return []
    rows = prj.jobs()
    status = dict(zip(rows["id"].astype(int), rows["status"]))
    names = dict(zip(rows["id"].astype(int), rows["name"]))
    busy = _busy_jobs(rows, exclude={int(by)} if by else ())   # active jobs and every job they read from
    imported = _imported_jobs(rows)                    # files another program made (Project.purge refuses them too)
    held = {os.path.realpath(r["path"]) for r in purged_rows(prj, states=("quarantined",))}
    data = {}
    cand = []                                          # (movie id, stem, kind, job id or 0, path)
    with prj._db() as c:
        for k in range(0, len(ids), 900):
            part = ids[k:k + 900]
            ph = ",".join("?" * len(part))
            mv = c.execute(f"SELECT id, stem, path, import_job FROM movies WHERE id IN ({ph})", part).fetchall()
            stem = {int(m): s for m, s, _, _ in mv}
            if "movie" in kinds:
                # a "movie" an import registered (ImportParticles / ImportMicrographs: another program's micrographs)
                # is not a raw movie of this project: owned by that import job, so refused as imported
                cand += [(int(m), s, "movie", int(ij) if ij is not None and int(ij) in imported else 0,
                          prj.abs(p)) for m, s, p, ij in mv]
            for j, m, p in c.execute(f"SELECT job_id, movie_id, path FROM micrographs WHERE movie_id IN ({ph})", part).fetchall():
                j, m = int(j), int(m)
                if j not in status:
                    continue
                if "micrograph" in kinds and p:
                    cand.append((m, stem.get(m, ""), "micrograph", j, prj.abs(p)))
                    if os.path.lexists(prj.abs(p) + ".m8z"):           # (micstore: its compact copy goes with it)
                        cand.append((m, stem.get(m, ""), "micrograph", j, prj.abs(p) + ".m8z"))
                if "cache" in kinds and stem.get(m):
                    if j not in data:
                        data[j] = prj.job(j).data_path
                    cand += [(m, stem[m], "cache", j, os.path.join(data[j], "Preview", stem[m] + ext))
                             for ext in (".png", ".2048.png", ".4096.png", ".ps.png", ".psfull.png", ".json")]   # (micview.RAW_SIZES)
                    cand.append((m, stem[m], "cache", j, os.path.join(data[j], "CpuDenoised", stem[m] + ".png")))  # (cpudenoise)
            if "stack" in kinds:
                for j, m, p in c.execute(f"SELECT job_id, movie_id, stack_path FROM chunks WHERE movie_id IN ({ph})", part).fetchall():
                    if int(j) in status and p and str(p).endswith((".mrcs", ".npy", ".i8z")):       # (stacks.json: an import's shared list)
                        cand.append((int(m), stem.get(int(m), ""), "stack", int(j), prj.abs(p)))
    out, seen = [], set()
    for m, s, kind, j, p in cand:
        if p in seen or (kind == "cache" and not os.path.lexists(p)):
            continue
        seen.add(p)
        why = ("imported: another program's file (not made by Celeris)" if j in imported else
               _why_not(prj, p, kind, j in busy, held))
        try:
            b = os.lstat(p).st_size if os.path.lexists(p) else 0
        except OSError:
            b = 0
        out.append(dict(movie_id=m, stem=s, kind=kind, job=names.get(j, ""), job_id=j, path=p, bytes=int(b), why=why))
    return out


def _kinds(kinds, raw: bool) -> tuple:
    return tuple(k for k in kinds if k in PURGE_KINDS and k != "movie") + (("movie",) if raw else ())


def plan_purge(prj, movie_ids, kinds=("micrograph", "stack", "cache"), raw: bool = False, by: int = 0) -> dict:
    """A dry run: what a purge of these micrographs would move and free, per kind, and what it refuses and why. The
    raw movies' size is reported either way (raw_bytes: what ticking "also raw movies" would add)."""
    kinds = _kinds(kinds, raw)
    files = micrograph_files(prj, movie_ids, kinds + (() if raw else ("movie",)), by=by)
    by = {k: dict(files=0, bytes=0, refused=0) for k in kinds}
    why: dict = {}
    raw_b = raw_n = 0
    for f in files:
        if f["kind"] == "movie" and not f["why"]:
            raw_b += f["bytes"]
            raw_n += 1
        if f["kind"] not in kinds:
            continue
        if f["why"]:
            by[f["kind"]]["refused"] += 1
            why[f["why"]] = why.get(f["why"], 0) + 1
        else:
            by[f["kind"]]["files"] += 1
            by[f["kind"]]["bytes"] += f["bytes"]
    ok = [f for f in files if f["kind"] in kinds and not f["why"]]
    shown = sorted((f for f in files if f["kind"] in kinds), key=lambda f: (bool(f["why"]), -f["bytes"]))[:40]
    return dict(micrographs=len({int(m) for m in movie_ids}), kinds=list(kinds), raw=bool(raw), files=len(ok),
                bytes=sum(f["bytes"] for f in ok), by_kind=by, refused=sum(why.values()), refused_why=why,
                raw_bytes=raw_b, raw_movies=raw_n, remote=bool(getattr(prj, "remote", False)),
                examples=[dict(path=prj.rel(f["path"]) if _under(f["path"], prj.root) else f["path"], kind=f["kind"],
                               bytes=f["bytes"], why=f["why"]) for f in shown])


def _held_path(prj, path: str, tag: str) -> str:
    """Where a file goes in a quarantine: Purged/<tag>/<its path in the project> for a project file, else beside it."""
    if _under(path, prj.root) and not any(os.path.islink(d) for d in _parents(path, prj.root)):
        return os.path.join(prj.root, QUARANTINE, tag, os.path.relpath(os.path.abspath(path), prj.root))
    return os.path.join(os.path.dirname(os.path.abspath(path)), _SIBLING, tag, os.path.basename(path))


def _rename(src: str, dst: str):
    """Move by rename only - never a copy (a raw movie copied across disks would take hours and need the space
    first); another filesystem raises OSError (EXDEV)."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.lexists(dst):
        raise FileExistsError(f"{dst} exists already")
    os.rename(src, dst)


def _write_manifest(prj, tag: str):
    import json
    rows = purged_rows(prj, tag, states=None)
    d = os.path.join(prj.root, QUARANTINE, tag)
    os.makedirs(d, exist_ok=True)
    tmp = os.path.join(d, f"manifest.json.tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(dict(tag=tag, root=prj.root, written=time.time(), files=rows), fh, indent=0)
    pathmap.replace(tmp, os.path.join(d, "manifest.json"))


def _not_remote(prj):
    if getattr(prj, "remote", False):
        raise PermissionError("refused on a cluster node: purge from the dashboard's machine")


def _confirmed(confirm, n: int) -> bool:
    try:
        return int(str(confirm).replace(",", "").strip()) == int(n)
    except (TypeError, ValueError):
        return False


def quarantine(prj, movie_ids, tag: str, confirm, kinds=("micrograph", "stack", "cache"), raw: bool = False,
               job_id: int = 0, log=print) -> dict:
    """Move these micrographs' files out of the way (nothing is deleted here): a rename into Purged/<tag>/ (or beside a
    file on another filesystem), each file recorded in the catalog table `purged` and in Purged/<tag>/manifest.json
    (original path, size, mtime, a fingerprint of its first and last MiB). confirm: the number of micrographs, as
    typed by the user. Files the dry run refuses stay where they are."""
    from .project import movie_fingerprint
    _not_remote(prj)
    ids = sorted({int(m) for m in movie_ids})
    if not ids:
        raise ValueError("no micrographs to purge")
    if not _confirmed(confirm, len(ids)):
        raise ValueError(f"type the number of micrographs to purge ({len(ids):,}) to confirm: nothing was moved")
    if not tag or "/" in tag or os.sep in tag or tag.startswith("."):
        raise ValueError(f"bad quarantine name {tag!r}")
    if purged_rows(prj, tag, states=None):
        raise ValueError(f"quarantine {tag} exists already")
    files = micrograph_files(prj, ids, _kinds(kinds, raw), by=job_id)
    moved, failed, b = 0, [], 0
    now = time.time()
    tried = {}                                         # movie id -> files that could have moved (refused / failed: kept)
    try:
        # file by file: stat and fingerprint (2 MiB read) outside the catalog, the rename, then its row in a
        # transaction of its own - one transaction over the whole move held the catalog's write lock for minutes
        # (running jobs then failed on "database is locked"), and a rollback after renames left files in the
        # quarantine with no row: off the list, and restore said nothing was held
        for f in files:
            if f["why"] not in ("", "gone already", "purged already"):
                tried[f["movie_id"]] = True            # a file that stays: the micrograph is not purged by this
            if f["why"]:
                continue
            src = f["path"]
            dst = _held_path(prj, src, tag)
            # its row first, then the rename: a process killed between the two left the file in the quarantine with no
            # row (off the list, restore said nothing was held). Killed now, the row names a file still in its place,
            # which restore reads as back already
            def record(held):
                with prj._db() as c:
                    c.execute(f"INSERT OR REPLACE INTO purged ({', '.join(_COLS)}) VALUES ({','.join('?' * len(_COLS))})",
                              (f["movie_id"], f["kind"], src, held, int(st.st_size), float(st.st_mtime), fp,
                               int(f["job_id"] or job_id), tag, "quarantined", now))

            def forget():
                try:
                    with prj._db() as c:
                        c.execute("DELETE FROM purged WHERE path=? AND tag=?", (src, tag))
                except Exception:                      # noqa: BLE001 - (the row stays: restore takes the file as back)
                    pass
            try:
                st = os.stat(src)
                fp = movie_fingerprint(src)[:16] if f["kind"] != "cache" else ""
                if os.path.lexists(dst):
                    raise FileExistsError(f"{dst} exists already")
            except OSError as e:
                failed.append(dict(path=src, error=str(e)))
                if not isinstance(e, FileNotFoundError):
                    tried[f["movie_id"]] = True
                continue
            try:
                record(dst)
            except Exception as e:                     # noqa: BLE001 - not recorded: the file stays where it is
                failed.append(dict(path=src, error=f"not recorded, not moved: {e}"))
                tried[f["movie_id"]] = True
                continue
            try:
                try:
                    _rename(src, dst)
                except OSError as e:                   # another filesystem below the project: beside the file
                    import errno
                    if e.errno != errno.EXDEV:
                        raise
                    dst = os.path.join(os.path.dirname(src), _SIBLING, tag, os.path.basename(src))
                    if os.path.lexists(dst):
                        raise FileExistsError(f"{dst} exists already")
                    record(dst)
                    _rename(src, dst)
            except Exception as e:                     # noqa: BLE001 - not moved: its row goes
                forget()
                failed.append(dict(path=src, error=str(e)))
                tried[f["movie_id"]] = True
                continue
            moved += 1
            b += int(st.st_size)
        with prj._db() as c:
            done = {int(r[0]) for r in c.execute("SELECT movie_id FROM purged WHERE tag=?", (tag,)).fetchall()}
            for m in ids:                              # a micrograph with nothing left to move is purged all the same;
                if m not in done and not tried.get(m):  # one whose files were refused or did not move is not (its files
                    c.execute(f"INSERT OR REPLACE INTO purged ({', '.join(_COLS)}) VALUES ({','.join('?' * len(_COLS))})",
                              (m, "none", f"<micrograph {m}>", "", 0, 0.0, "", int(job_id), tag, "quarantined", now))
    finally:
        _write_manifest(prj, tag)
    log(f"[purge] {tag}: {moved:,} files of {len(ids):,} micrographs moved ({b / 1e9:.2f} GB), {len(failed)} failed")
    _audit_files(prj, tag, "data.quarantined", micrographs=len(ids), moved=moved, bytes=b, n_failed=len(failed),
                 kinds=list(_kinds(kinds, raw)), by_job=job_id)
    return dict(tag=tag, micrographs=len(ids), moved=moved, bytes=b, failed=failed[:20], n_failed=len(failed),
                refused=sum(1 for f in files if f["why"]))


def _audit_files(prj, tag: str, action: str, **details):
    """The audit entry of a quarantine step, and the checksum rows of its files: purged while held or deleted, as they
    were (to be checked again) when put back."""
    from . import audit, integrity
    jobs = set()
    try:
        with prj._db() as c:
            rows = c.execute("SELECT path, state FROM purged WHERE tag=? AND kind != 'none'", (tag,)).fetchall()
            jobs |= {r[0] for r in c.execute("SELECT DISTINCT job_id FROM purged WHERE tag=? AND job_id", (tag,))}
            for path, state in rows:
                k = integrity._key(prj, path)
                jobs |= {r[0] for r in c.execute("SELECT job_id FROM files WHERE path=? AND job_id IS NOT NULL", (k,))}
                if state in ("quarantined", "deleted"):
                    c.execute("UPDATE files SET status='purged', note=? WHERE path=?", (f"{state} ({tag})", k))
                elif state == "restored":
                    c.execute("UPDATE files SET status=CASE WHEN sha256 IS NULL THEN 'pending' ELSE 'done' END, note=? "
                              "WHERE path=? AND status='purged'", (f"restored ({tag})", k))
    except Exception:                                  # noqa: BLE001 - the files have moved: the entry still goes in
        pass
    seq = audit.record(prj, action, None, tag=tag, jobs=sorted(jobs), **details)
    audit.supersede(prj, jobs, seq, action)            # (their finalised records: files of them moved or deleted)


def quarantines(prj) -> list[dict]:
    """Every purge: tag, micrographs, files held / deleted / restored and their bytes."""
    try:
        rows = purged_rows(prj, states=None)
    except Exception:                                  # noqa: BLE001
        return []
    out: dict = {}
    for r in rows:
        q = out.setdefault(r["tag"], dict(tag=r["tag"], micrographs=set(), quarantined=0, deleted=0, restored=0,
                                          bytes_held=0, bytes_deleted=0, time=r["time"], job_id=r["job_id"], kinds={}))
        q["micrographs"].add(r["movie_id"])
        if r["kind"] != "none":
            q[r["state"]] = q.get(r["state"], 0) + 1
            if r["state"] == "quarantined":
                q["bytes_held"] += r["bytes"]
                q["kinds"][r["kind"]] = q["kinds"].get(r["kind"], 0) + 1
            elif r["state"] == "deleted":
                q["bytes_deleted"] += r["bytes"]
    for q in out.values():
        q["micrographs"] = len(q["micrographs"])
        q["state"] = "held" if q["quarantined"] else "deleted" if q["deleted"] else "restored"
    return sorted(out.values(), key=lambda q: -q["time"])


def restore(prj, tag: str, log=print) -> dict:
    """Rename a quarantine's files back to where they were (a file whose place is taken stays held); its micrographs
    are no longer purged. Files deleted by empty_quarantine do not come back."""
    _not_remote(prj)
    rows = purged_rows(prj, tag, states=("quarantined",))
    if not rows:
        raise ValueError(f"nothing is held in quarantine {tag!r}")
    back, failed = 0, []
    for r in rows:                                   # each file renamed, then recorded in its own transaction (as
        moved = False                                # quarantine): all rows in one transaction after every rename left
        if r["kind"] != "none":                      # a file back in place with its row still "quarantined" when the
            try:                                     # write failed (a locked catalog) - purged for good, no restore
                if not os.path.lexists(r["held"]) and os.path.isfile(r["path"]) \
                        and os.path.getsize(r["path"]) == int(r["bytes"] or 0):
                    pass                             # (back already: an earlier restore's rename, its row not written)
                else:
                    _rename(r["held"], r["path"])
                    moved = True
            except OSError as e:
                failed.append(dict(path=r["path"], error=str(e)))
                continue
            back += 1
        try:
            with prj._db() as c:
                c.execute("UPDATE purged SET state='restored', time=? WHERE path=? AND tag=?",
                          (time.time(), r["path"], tag))
        except BaseException:
            if moved:                                # (not recorded: held again, as its row says)
                try:
                    _rename(r["path"], r["held"])
                except OSError:
                    pass
            raise
    _write_manifest(prj, tag)
    _tidy(prj, [r["held"] for r in rows if r["held"]])
    log(f"[purge] {tag}: {back:,} files restored, {len(failed)} failed")
    _audit_files(prj, tag, "data.restored", restored=back, n_failed=len(failed))
    return dict(tag=tag, restored=back, failed=failed[:20], n_failed=len(failed))


def _tidy(prj, held: list):
    """Remove the empty folders a quarantine made (never above Purged/<tag> or .celeris_purged)."""
    for d in sorted({os.path.dirname(h) for h in held}, key=len, reverse=True):
        while d and (QUARANTINE in d.split(os.sep) or _SIBLING in d.split(os.sep)) \
                and os.path.basename(d) not in (QUARANTINE, _SIBLING):
            try:
                os.rmdir(d)
            except OSError:
                break
            d = os.path.dirname(d)


EMPTY_BATCH = 200               # files deleted per catalog transaction of empty_quarantine


def empty_quarantine(prj, tag: str, confirm, log=print) -> dict:
    """Delete a quarantine's files for good - the only permanent delete. confirm: the number of files held, typed."""
    _not_remote(prj)
    rows = [r for r in purged_rows(prj, tag, states=("quarantined",)) if r["kind"] != "none"]
    if not rows:
        raise ValueError(f"nothing is held in quarantine {tag!r}")
    if not _confirmed(confirm, len(rows)):
        raise ValueError(f"type the number of files held in {tag} ({len(rows):,}) to confirm: nothing was deleted")
    n = b = 0
    gone = []                                          # deleted, their rows not written yet

    def record(last=False):
        # rows in batches of EMPTY_BATCH, each its own transaction: one transaction over every delete held the catalog's
        # write lock for the whole of it, and when its commit failed every file was gone with every row still
        # "quarantined" (nothing a second run could finish: it skipped rows without a held file)
        if not gone and not last:
            return
        with prj._db() as c:
            c.executemany("UPDATE purged SET state='deleted', time=? WHERE path=? AND tag=?",
                          [(time.time(), q, tag) for q in gone])
            if last:
                c.execute("UPDATE purged SET state='deleted', time=? WHERE tag=? AND kind='none' AND state='quarantined'",
                          (time.time(), tag))
        gone.clear()
    for r in rows:
        h = r["held"]
        if h and not os.path.lexists(h) and not os.path.lexists(r["path"]) \
                and (QUARANTINE in h.split(os.sep) or _SIBLING in h.split(os.sep)):
            gone.append(r["path"])                 # deleted by an earlier run whose row was not written
            n += 1
            b += r["bytes"]
        elif os.path.islink(h) or not os.path.isfile(h) or not (QUARANTINE in h.split(os.sep) or _SIBLING in h.split(os.sep)):
            continue                               # only a file inside a quarantine folder, never a link
        else:
            try:
                os.remove(h)
            except OSError:
                continue
            n += 1
            b += r["bytes"]
            gone.append(r["path"])
        if len(gone) >= EMPTY_BATCH:
            record()
    record(last=True)
    _write_manifest(prj, tag)
    _tidy(prj, [r["held"] for r in rows])
    log(f"[purge] {tag}: {n:,} files deleted ({b / 1e9:.2f} GB)")
    _audit_files(prj, tag, "data.quarantine_emptied", deleted=n, bytes=b)
    return dict(tag=tag, deleted=n, bytes=b)
