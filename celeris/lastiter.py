# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The last completed iteration of a running classification or refinement, kept on disk as it runs, so a job that
dies at any point - killed, out of memory, the machine restarted - leaves usable data behind (before it, a
two-hour Class2D lost to a restart left only the page's progress file, live.json, which is removed on a clean end and
holds thumbnails, not data).

data/NNN/last_iteration/ holds one record: record.json, written last by temp + replace, names the files of one
iteration (each file name starts with that record's tag):
  2D (Class2D, also each Live round, from its snapshot thread - jobs_class2d.run_class2d): <tag>_classes.mrcs (the
      class averages at the working sampling, box_a / bmax A/px), <tag>_gallery.png, <tag>_particles.npz (uid; cls
      0-based, -1 for a particle no iteration has visited yet; psi, shift_x_a, shift_y_a, maxprob - the engine's
      signs, as the job's particle table; copy for symmetry copies) - at most every EVERY_S after a completed
      iteration, and once more at the end of each round and of the run - before its results are written - and at an
      error (engine Classifier2D.iteration_state: that iteration's
      per-particle state and a host copy of its classes, taken together at the end of iterate; the uids of the
      classifier's rows are set on it with its session - jobs_class2d._track).
  3D (every job live.live_maps wraps: Class3D, Refine3D, InitialModel, HeteroRefine, LocalRefine, ...): <tag>_mK.mrc,
      the current map of each model (the mean of its half maps) at the iteration's box - at most every MAPS_EVERY_S
      and at each new stage (full-size maps are tens to hundreds of MB); the maps still waiting when the job fails are
      written then. No per-particle poses yet: refine_particles' rows are not mapped
      to particle uids where abinitio.LIVE is called.
Files are written and synced before record.json names them (itself synced, with its folder) and the older record's
files removed after it, so at any moment (SIGKILL, power loss) record.json names complete files. One record is written
at a time per process (_LOCK); record.json also names the particles input it was made from (a record carried over a
change of inputs is not used).

What reads it: the failed / stopped job's page (webapp_jobs `last_iteration`: the note and the classes / maps), the
class gallery and a Select of those classes (gallery.class_gallery, jobs_class2d.select_classes: a partial selection
says so in its warnings), Class2D init_refs (class2d_seeds) - only while the job has no particle table of its own (a
Live Class2D's finished rounds are its results). A job that finishes has its record removed (its results replace
it: Project.set_status "finished" -> clear, after which this process writes none for the job until open_run).
A Select of a stopped job's classes records the iteration (params and audit entry `partial`), trips the review check
partial_classes, holds neither in its selection nor its left-out output the particles not classified yet; an
InitialModel does not start from its classes (the class route reads a finished job's session). Project.clear_run (Restart / Change settings of a stopped or failed job) moves data/NNN to the
Trash and links the record back (carry), so the new run keeps it until its own first record replaces it;
Project.restore_run puts such a carried copy aside (back if the restore fails) and removes it after.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import shutil
import threading
import time

import numpy as np

from . import pathmap

DIR = "last_iteration"
RECORD = "record.json"
EVERY_S = 30.0            # 2D: a record at most this often (355k particles, K 50: ~0.3 s a record on its own thread,
                          # iterations of minutes - cheap enough to keep every one of them on such a job)
MAPS_EVERY_S = 120.0      # 3D: the maps at most this often, and at each new stage (a 256 px map: 67 MB, 0.2-0.4 s on
                          # the writer thread; its host copy is the hook's only cost on the job's own thread)
_LOCK = threading.RLock()  # one record written or removed at a time in a process (a writer thread still finishing a
                          # slow write when the job's thread writes its last one or removes the record)
_CLOSED: set = set()      # record folders of runs that finished in this process: a writer thread late after the
                          # finish writes nothing (open_run opens the folder again for a new run)


def record_dir(job) -> str:
    return os.path.join(job.data_path, DIR)


def has_table(job) -> bool:
    """The job has results of its own: a particle table with rows and its classes.mrcs (finished, or a Live Class2D's
    finished round) - what its gallery and Select then read, not the record. (An index without shards, or a table
    without classes - a run killed while it wrote them - is not.)"""
    try:
        with open(os.path.join(job.path, "particles", "index.json"), encoding="utf-8") as fh:
            if not json.load(fh).get("shards"):
                return False
    except (OSError, ValueError, AttributeError):
        return False
    return bool(job.find("classes.mrcs"))


def _num(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, 3) if math.isfinite(x) else None


def read(job) -> dict | None:
    """The job's record (record.json) with `paths` {key: absolute path}, or None when it has none whole."""
    d = record_dir(job)
    try:
        with open(os.path.join(d, RECORD), encoding="utf-8") as fh:
            rec = json.load(fh)
    except (OSError, ValueError):
        return None
    paths = {}
    for k, f in (rec.get("files") or {}).items():
        p = os.path.join(d, os.path.basename(str(f)))
        if not os.path.isfile(p):
            return None
        paths[k] = p
    rec["paths"] = paths
    return rec


def usable(job) -> dict | None:
    """The record a job's page, gallery and Select use: one that exists, for a job not running and without a particle
    table of its own (a Live Class2D's finished rounds are its results), made from the particles the job takes now (a
    record carried over a change of inputs is not: its particles are another job's)."""
    if getattr(job, "status", None) in ("running", "queued", "waiting", "finished"):
        return None
    if job.type == "Class2D" and has_table(job):
        return None
    rec = read(job)
    if rec is not None and "input" in rec and str(rec["input"]) != str(_input(job)):
        return None
    return rec


def class2d_record(job) -> dict | None:
    """A stopped Class2D's 2D record (usable), or None: what its gallery, a Select of its classes, the Select's figures
    and the input cards' picture read instead of the finished job's classes.mrcs and particle table."""
    if getattr(job, "type", None) != "Class2D":
        return None
    rec = usable(job)
    return rec if rec is not None and rec.get("kind") == "2d" else None


def _input(job):
    return (job.params or {}).get("particles")


def map_paths(rec: dict) -> list[str]:
    return [rec["paths"][f"m{k + 1}"] for k in range(int(rec.get("models") or 0)) if f"m{k + 1}" in rec["paths"]]


def previous_run(job, rec: dict) -> bool:
    """The record is of an earlier run of the job (carried by a restart), not of the run that ended last."""
    if rec.get("carried"):
        return True
    a, b = rec.get("run_started"), (job.params or {}).get("run_started")
    return a is not None and b is not None and str(a) != str(b)


def note(job, rec: dict) -> str:
    """The page's sentence about the record."""
    one = rec.get("kind") == "3d" and int(rec.get("models") or 1) == 1
    what = "classes" if rec.get("kind") == "2d" else "map" if one else "maps"
    are = "this is" if one else "these are"
    it, n = int(rec.get("it") or 0), int(rec.get("n_iter") or 0)
    at = f"iteration {it} of {n}" if n >= it > 0 else f"iteration {it}"
    stage = rec.get("stage")
    if stage and rec.get("kind") == "3d":
        at = f"{at} ({STAGES.get(stage, stage)})"
    if previous_run(job, rec):
        return f"Its previous run stopped at {at}; {are} that run's last {what}, kept until this run keeps its own."
    return f"The job stopped at {at}; {are} its last {what}."


def use(project, job, rec: dict) -> str:
    """What the user can do with the record (the page's second sentence)."""
    if rec.get("kind") == "2d":
        return (f"Save selection makes a Select of these classes (marked partial); a new Class2D can start from them "
                f"with init_refs {job.id}.")
    files = ", ".join(project.rel(p) for p in map_paths(rec))
    return f"A Refine3D can start from {'this map' if int(rec.get('models') or 1) == 1 else 'one of them'} with " \
           f"reference_map: {files}."


STAGES = {"classes": "starts from the class averages", "sgd": "projection matching", "refine": "refinement",
          "class3d": "3D classification"}


def partial_warning(job, rec: dict) -> str:
    """A Select of a stopped Class2D's last classes: in its summary's warnings (review.CHECKS partial_classes)."""
    it, n = int(rec.get("it") or 0), int(rec.get("n_iter") or 0)
    return (f"chosen from the classes of {job.name} at iteration {it}" + (f" of {n}" if n >= it > 0 else "")
            + ", when it stopped before finishing: check them, or classify these particles again")


def partial_of(rec: dict) -> dict:
    """What a Select of the record's classes records of it (its params and audit entry): the iteration, the run and
    when the record was written."""
    return dict(it=rec.get("it"), n_iter=rec.get("n_iter"), run_started=rec.get("run_started"),
                written=rec.get("written"), visited=rec.get("visited"), particles=rec.get("particles"))


def particles(rec: dict) -> dict:
    with np.load(rec["paths"]["particles"]) as z:
        return {k: np.asarray(z[k]) for k in z.files}


def page(project, job) -> dict | None:
    """What the job page shows of a stopped job's record (webapp_jobs.project_job `last_iteration`), or None."""
    rec = usable(job)
    if rec is None:
        return None
    out = dict(kind=rec.get("kind"), it=rec.get("it"), n_iter=rec.get("n_iter"), res=rec.get("res"),
               written=rec.get("written"), note=note(job, rec), use=use(project, job, rec),
               previous_run=previous_run(job, rec))
    if rec.get("kind") == "2d":
        out.update(classes=rec.get("classes"), particles=rec.get("particles"), visited=rec.get("visited"),
                   classes_file=project.rel(rec["paths"]["classes"]))
    else:
        out.update(maps=[project.rel(p) for p in map_paths(rec)], counts=rec.get("counts"), stage=rec.get("stage"))
    return out


def _sync(path: str, folder: bool = False) -> None:
    """The file (or folder entry) on the disk before the next step relies on it: a power cut must not leave a record
    naming files the disk never got. A file that cannot be synced raises (the record is not written, the older one
    stays); a folder is synced where the system allows it (not on Windows: folders cannot be opened there)."""
    if folder:
        try:
            fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        except OSError:
            return
        try:
            os.fsync(fd)
        except OSError as e:                         # (EINVAL: a file system without folder sync)
            import errno
            if e.errno not in (errno.EINVAL, errno.ENOTSUP, errno.EBADF, errno.EACCES):
                raise
        finally:
            os.close(fd)
        return
    with open(path, "rb+") as fh:
        os.fsync(fh.fileno())


def _names_tag(d: str, tag: str) -> bool:
    """record.json names this tag's files (it was replaced, whatever came after)."""
    try:
        with open(os.path.join(d, RECORD), encoding="utf-8") as fh:
            return any(str(f).startswith(tag + "_") for f in (json.load(fh).get("files") or {}).values())
    except (OSError, ValueError, AttributeError):
        return False


def _commit(job, files: dict, head: dict) -> dict:
    """files {key: (suffix, write(path))} written as <tag>_<suffix> and synced, then record.json naming them (synced),
    then the files of every older record removed. Returns the record with its paths."""
    d = record_dir(job)
    with _LOCK:
        if os.path.abspath(d) in _CLOSED:
            return None
        if not os.path.isdir(d):
            os.makedirs(d, exist_ok=True)
            _sync(os.path.dirname(d), folder=True)
        tag = f"{time.time_ns():x}"
        names = {}
        mine = f".tmp{os.getpid()}_{threading.get_ident()}_"
        try:
            for key, (suffix, write) in files.items():
                name = f"{tag}_{suffix}"
                write(os.path.join(d, name))         # (each writer writes whole: temp + replace)
                names[key] = name
            for f in os.listdir(d):                  # (with a theme's variant beside a figure)
                if f.startswith(tag + "_"):
                    _sync(os.path.join(d, f))
            _sync(d, folder=True)
            rec = dict(head, files=names, written=round(time.time(), 3))
            tmp = os.path.join(d, mine + RECORD)
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(rec, fh, allow_nan=False)
                fh.flush()
                os.fsync(fh.fileno())
            pathmap.replace(tmp, os.path.join(d, RECORD))
            _sync(d, folder=True)
        except BaseException:
            if not _names_tag(d, tag):               # (not published: this record's files go, the older one stays)
                for f in os.listdir(d):
                    if f.startswith(tag + "_") or f.startswith(mine):
                        with contextlib.suppress(OSError):
                            os.remove(os.path.join(d, f))
            raise
        for f in os.listdir(d):
            if f != RECORD and not f.startswith(tag + "_"):
                with contextlib.suppress(OSError):
                    p = os.path.join(d, f)
                    shutil.rmtree(p) if os.path.isdir(p) and not os.path.islink(p) else os.remove(p)
    return dict(rec, paths={k: os.path.join(d, n) for k, n in names.items()})


def _savez(path: str, **arrays):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    pathmap.replace(tmp, path)


def write_2d(project, job, clf, src=None, extra: dict | None = None, state: dict | None = None) -> dict | None:
    """A 2D classification's last completed iteration as the job's record: state (else clf.iteration_state, taken at the
    end of the iteration: per-particle state and the classes) and the particle uids of the classifier's rows -
    clf.row_uids, set with the session (jobs_class2d._track), else src's parts. None without a state."""
    st = state if state is not None else getattr(clf, "iteration_state", None)
    if not st:
        return None
    rows = np.asarray(st["rows"])
    uids = getattr(clf, "row_uids", None)
    copies = getattr(clf, "row_copies", None)
    if uids is None:
        if src is None:
            return None
        uids = src.parts["celUid"].to_numpy(np.int64)
        copies = src.parts["celCopy"].to_numpy(np.int16) if "celCopy" in src.parts else None
    uid = np.asarray(uids, np.int64)[rows]
    cls = np.asarray(st["cls"], np.int16)
    imgs = np.asarray(clf.class_images(st["classes"]) if st.get("classes") is not None else clf.class_images(),
                      np.float32)
    K = len(imgs)
    pops = np.bincount(cls[cls >= 0].astype(np.int64), minlength=K)[:K]
    apix = float(clf.box_a) / imgs.shape[-1]
    it = int(st["it"])
    n_iter = max(int(st.get("n_iter") or getattr(clf.p, "n_iter", 0) or 0), it)
    cols = dict(uid=uid, cls=cls, psi=np.asarray(st["psi"], np.float32),
                shift_x_a=np.asarray(st["offsets"][:, 0], np.float32),
                shift_y_a=np.asarray(st["offsets"][:, 1], np.float32), maxprob=np.asarray(st["maxprob"], np.float32))
    if copies is not None:                           # (symmetry-expanded rows: one per uid and copy)
        cols["copy"] = np.asarray(copies, np.int16)[rows]

    def gallery(path):
        from .plots import gallery as draw
        draw(path, imgs, pops, apix, title=f"{job.name} · iteration {it} of {n_iter}", tile=128)
    rnd = getattr(clf, "live_round", None)
    head = dict(kind="2d", job=job.name, it=it, n_iter=n_iter, res=_num(st.get("res")), classes=K,
                particles=int(len(uid)), visited=int((cls >= 0).sum()), pops=[int(x) for x in pops], apix=round(apix, 5),
                run_started=(job.params or {}).get("run_started"), input=_input(job),
                **({"round": int(rnd)} if rnd else {}), **(extra or {}))
    return _commit(job, dict(classes=("classes.mrcs", lambda p: project.write_mrc(p, imgs, apix)),
                             particles=("particles.npz", lambda p: _savez(p, **cols)),
                             gallery=("gallery.png", gallery)), head)


def write_3d(project, job, maps: list, apix: float, head: dict) -> dict:
    """A 3D job's current maps (real-space arrays, one per model, at the iteration's box; apix their pixel size) as its
    record; head: stage, it, n_iter, res (per model), counts (particles per model or None)."""
    files = {f"m{k + 1}": (f"m{k + 1}.mrc", (lambda m: lambda p: project.write_mrc(p, m, apix))(m))
             for k, m in enumerate(maps)}
    h = dict(kind="3d", job=job.name, stage=head.get("stage"), it=int(head.get("it") or 0),
             n_iter=int(head.get("n_iter") or 0), res=[_num(r) for r in (head.get("res") or [])],
             counts=head.get("counts"), models=len(maps), box=int(np.shape(maps[0])[0]) if maps else 0,
             apix=round(float(apix), 5), run_started=(job.params or {}).get("run_started"), input=_input(job))
    return _commit(job, files, h)


def open_run(job) -> None:
    """A run of the job starts writing records (after a finished run in the same process). Never raises."""
    try:
        with _LOCK:
            _CLOSED.discard(os.path.abspath(record_dir(job)))
    except Exception:                                # noqa: BLE001 - (a job without a data folder: no record)
        pass


def clear(job) -> None:
    """The record removed, and none written by this process until open_run (Project.set_status finished: the
    results replace it). Never raises."""
    try:
        with _LOCK:
            d = os.path.abspath(record_dir(job))
            _CLOSED.add(d)
            shutil.rmtree(d, ignore_errors=True)
    except Exception:                                # noqa: BLE001 - a record left over is only disk space
        pass


def carry(old_data: str, job) -> bool:
    """Project.clear_run: the record of the run just moved to the Trash (old_data: its data folder there) linked back
    into the job's data folder (hard links where the disk allows, else copies), marked carried - the new run keeps it
    until its own first record replaces it. Never raises; True when carried."""
    src = os.path.join(old_data, DIR)
    if not os.path.isfile(os.path.join(src, RECORD)):
        return False
    dst = record_dir(job)
    try:
        with open(os.path.join(src, RECORD), encoding="utf-8") as fh:
            rec = json.load(fh)
        os.makedirs(dst, exist_ok=True)
        for f in (rec.get("files") or {}).values():
            a, b = os.path.join(src, os.path.basename(str(f))), os.path.join(dst, os.path.basename(str(f)))
            try:
                os.link(a, b)
            except OSError:
                shutil.copy2(a, b)
        rec["carried"] = True
        tmp = os.path.join(dst, f".tmp{os.getpid()}_{RECORD}")
        with open(tmp, "w", encoding="utf-8") as fh:  # (a new file: the Trash's record.json is not written through
            json.dump(rec, fh, allow_nan=False)       # a link)
        pathmap.replace(tmp, os.path.join(dst, RECORD))
        return True
    except Exception as e:                           # noqa: BLE001 - the record stays in the Trash
        print(f"[project] {job.name}: its last run's last iteration not kept beside the new run ({e!r})", flush=True)
        shutil.rmtree(dst, ignore_errors=True)
        return False


def only_carried(job) -> bool:
    """The job's data folder holds nothing but a carried record (Project.restore_run may remove it)."""
    d = job.data_path
    try:
        if os.path.islink(d) or set(os.listdir(d)) != {DIR}:
            return False
        with open(os.path.join(d, DIR, RECORD), encoding="utf-8") as fh:
            return bool(json.load(fh).get("carried"))
    except (OSError, ValueError):
        return False
