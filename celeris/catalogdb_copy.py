# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""The project catalog's file (catalogdb.py), rows from the project's folders and copies: the audit entry of a
repair, job rows from job.json, a map's box, a catalog or a whole project copied."""
from __future__ import annotations

from . import modparts
modparts.part(__name__, "catalogdb")          # (this file's code runs in catalogdb's namespace: modparts.include)

import glob
import json
import os
import shutil
import sqlite3
import tempfile

from . import pathmap
from .catalogdb_base import (
    BACKUPS, DAMAGED, DB_NAME, OWNER, WRITER, WRITER_LOCK, REPAIRING, REPAIR_LOCK, _read_json, _ro_uri, damaged,
    journal_mode)


def _audit_event(root: str, action: str, rep: dict, log=print) -> dict | None:
    """The repair / rebuild as an entry of the audit trail, appended to the chain as it now is (no entry before it is
    changed), with that chain's verification - entries lost with a damaged page leave a gap the verification reports,
    and the entry says so - then the head anchored again (audit.anchor). Returns the verification's summary."""
    try:
        from . import audit
        from .project import Project
        prj = Project(root)
        ver = audit.verify(prj)
        chain = dict(ok=ver["ok"], entries=ver["entries"], problems=ver["problems"][:20],
                     anchors_not_in_chain=len((ver.get("anchors") or {}).get("bad") or []))
        if action == "catalog.repaired":
            note = ("the catalog file was repaired after damage (sqlite3 .recover or row-by-row salvage, rows lost "
                    "filled from the backup named here by primary key); no entry of the trail was changed. "
                    + ("The chain verifies." if ver["ok"] else
                       "The chain does not verify across the damage: entries lost with damaged pages (and not in the "
                       "backup) are missing; the problems are listed here, and the damaged file is kept in `aside`."))
        else:
            note = ("the catalog was rebuilt from the job folders: the audit trail, checksums, finalised records and "
                    "signatures held only in the catalog could not be rebuilt - this chain begins here; the previous "
                    "catalog file (with the earlier trail, as it was) is kept in `aside`, its anchor file beside it")
        det = {k: rep.get(k) for k in ("status", "how", "aside", "filled", "made_from_folders", "problems",
                                        "not_rebuilt", "lost_and_found") if rep.get(k) not in (None, [], {})}
        audit.record(prj, action, None, note=note, chain=chain, **det)
        audit.anchor(prj, why=action)
        if not ver["ok"]:
            log(f"[catalog] the audit trail does not verify across the {action.split('.')[1]} catalog "
                f"({len(ver['problems'])} problems): recorded in its {action} entry")
        return chain
    except Exception as e:                          # noqa: BLE001 - the repair is done; say why the entry is not
        log(f"[catalog] the {action} entry of the audit trail was not written: {type(e).__name__}: {e}")
        return None


# ---------------------------------------------------------------------------------------------- rebuild
def _job_json_row(path: str, status: str | None = None):
    """A jobs row from a job folder's job.json (None when it has none)."""
    d = _read_json(os.path.join(path, "job.json"))
    if not d or "id" not in d or "type" not in d:
        return None
    name = os.path.basename(path.rstrip("/"))
    ins = d.get("inputs") or {}
    # in the file's order, which is the order the job was made with (the source first: Project.lineage "nearest
    # first", mapcatalog / report / helsearch read inputs[0]); sorted, a rebuilt catalog named another job there
    inputs = [int(k) for k in (ins.keys() if isinstance(ins, dict) else ins)]
    params = d.get("params") or {}
    t = float(d.get("updated") or os.path.getmtime(os.path.join(path, "job.json")))
    created = float(params.get("run_started") or 0) or min(t, os.path.getmtime(path))
    return (int(d["id"]), d["type"], name, d.get("label") or "", json.dumps(params, default=str), json.dumps(inputs),
            status or d.get("status") or "failed", created, t)


def _jobs_from_folders(fin: sqlite3.Connection, root: str, only_missing: bool = False) -> tuple[list[str], list[str]]:
    """jobs rows made from jobs/*/job.json (and Trash/*/job.json as deleted, for numbers no job folder has): (names
    made, folders that could not be read)."""
    have = {int(r[0]) for r in fin.execute("SELECT id FROM jobs")} if only_missing else set()
    made, bad = [], []
    for p in sorted(glob.glob(os.path.join(root, "jobs", "[0-9][0-9][0-9]*_*"))):
        if not os.path.isdir(p):
            continue
        try:
            r = _job_json_row(p)
        except (OSError, ValueError, TypeError) as e:
            r, why = None, str(e)
        else:
            why = "no readable job.json"
        if r is None:
            bad.append(f"{os.path.basename(p)}: {why}")
            continue
        if r[0] in have:
            continue
        fin.execute("INSERT OR IGNORE INTO jobs VALUES (?,?,?,?,?,?,?,?,?)", r)
        have.add(r[0])
        made.append(r[2])
    for p in sorted(glob.glob(os.path.join(root, "Trash", "*", "job.json")) +
                    glob.glob(os.path.join(root, "Trash", "*", "job", "job.json"))):
        try:
            r = _job_json_row(os.path.dirname(p), status="deleted")
        except (OSError, ValueError, TypeError):
            continue
        if r is None or r[0] in have:
            continue
        r = r[:2] + (r[2] if r[2][:3].isdigit() else f"{r[0]:03d}_deleted",) + r[3:]
        try:
            fin.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?)", r)
        except sqlite3.IntegrityError:               # (a name a live job has: numbered apart)
            fin.execute("INSERT OR IGNORE INTO jobs VALUES (?,?,?,?,?,?,?,?,?)",
                        r[:2] + (f"{r[2]}_deleted{r[0]}",) + r[3:])
        have.add(r[0])
        made.append(r[2] + " (deleted)")
    fin.commit()
    return made, bad


_STATS_ADDED = ("movie", "micrograph", "apix", "shape", "defocus_u", "defocus_v", "angle", "fit_res_a", "ctf",
                "shifts", "local")


def _mrc_box(path: str):
    """(box, apix) from an MRC header (a compact .npy stack: its records' box, apix from particles_format.json), None
    when unreadable."""
    import struct
    if path.endswith((".npy", ".i8z")):
        from .particlestore import meta_of, stack_shape
        try:
            return stack_shape(path)[1], (float(meta_of(path).get("apix") or 0) or None)
        except (OSError, ValueError):
            return None
    try:
        with open(path, "rb") as f:
            h = f.read(52)
        nx = struct.unpack("<i", h[0:4])[0]
        a = struct.unpack("<f", h[40:44])[0]
        mx = struct.unpack("<i", h[28:32])[0] or nx
        return nx, (a / mx if mx else None)
    except (OSError, struct.error):
        return None


# ---------------------------------------------------------------------------------------------- copies
def copy_catalog(src_db: str, dst: str) -> str:
    """A consistent copy of a catalog as a file of its own: SQLite's online backup into a temporary file on this
    machine's disk, put in the rollback journal (a backup inherits the source's WAL flag from its header, and WAL on a
    network file system corrupts), checked, copied to dst under a temporary name and renamed. The next connection
    there switches it to WAL when dst lies on a local disk."""
    tmpd = tempfile.mkdtemp(prefix="celeris_copy_")
    try:
        tmp = os.path.join(tmpd, "copy.db")
        s = sqlite3.connect(_ro_uri(src_db), uri=True, timeout=60)
        t = sqlite3.connect(tmp)
        try:
            s.backup(t)
            t.execute("PRAGMA journal_mode=DELETE")
            t.commit()
            probs = [str(r[0]) for r in t.execute("PRAGMA quick_check(20)").fetchall()]
        finally:
            t.close()
            s.close()
        if probs != ["ok"]:
            raise RuntimeError(f"the copy of {src_db} fails quick_check ({'; '.join(probs[:2])}): repair the catalog "
                               "first (celeris repair-catalog)")
        os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
        part = f"{dst}.part{os.getpid()}"
        shutil.copyfile(tmp, part)
        with open(part, "rb+") as f:
            os.fsync(f.fileno())
        pathmap.replace(part, dst)
        return dst
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)


COPY_SKIP = (DB_NAME, DB_NAME + "-wal", DB_NAME + "-shm", DB_NAME + "-journal", BACKUPS, "Trash", OWNER, WRITER,
             WRITER_LOCK, REPAIRING, REPAIR_LOCK, DAMAGED, ".cluster_follower.json", "live.json")


def copy_project(src: str, dst: str, data: str = "copy", force: bool = False, log=print) -> dict:
    """A copy of a project in a new folder dst: its catalog by copy_catalog (consistent while the source is in use, in
    the rollback journal; copied first, put in place last), every other file as it is - except the source's backups,
    Trash, live session and the records of who serves, repairs or follows it. data: copy (data/ copied too), link
    (dst/data/NNN symbolic links to the source's job data folders: nothing heavy copied; the copy's new jobs get folders
    of their own, but re-running, resuming or purging a copied job would change the source's files) or none (no data:
    the copy's micrographs and stacks would have to be made again). Job or data folders that are links stay links to
    the same place. Jobs running, queued or waiting in the source are refused unless force, which marks them cancelled
    in the copy. Settings naming absolute paths inside the source still name them. A failed copy is removed."""
    src, dst = os.path.abspath(src), os.path.abspath(dst)
    if not os.path.isfile(os.path.join(src, DB_NAME)):
        raise FileNotFoundError(f"no Celeris project at {src}")
    if os.path.exists(dst) and (not os.path.isdir(dst) or os.listdir(dst)):
        raise FileExistsError(f"{dst} exists and is not an empty folder")
    a, b = (os.path.join(pathmap.key(os.path.realpath(p)), "") for p in (src, dst))
    if b.startswith(a):                              # (also src itself; on Windows whatever the letter case)
        raise ValueError(f"{dst} lies inside the project {src}")
    if damaged(src):
        raise RuntimeError(f"the catalog of {src} is recorded as damaged: repair it first (celeris repair-catalog)")
    if data not in ("copy", "link", "none"):
        raise ValueError("data: copy, link or none")
    c = sqlite3.connect(_ro_uri(os.path.join(src, DB_NAME)), uri=True, timeout=60)
    try:
        active = [r[0] for r in c.execute("SELECT name FROM jobs WHERE status IN ('running', 'queued', 'waiting')")]
    finally:
        c.close()
    if active and not force:
        raise RuntimeError(f"{len(active)} jobs of {src} are running, queued or waiting ({', '.join(active[:5])}"
                           f"{' ...' if len(active) > 5 else ''}): let them end first, or copy with force (they are then "
                           "cancelled in the copy)")
    from .storage import claim_links             # src's folders on other disks marked as src's before their links are
    claim_links(src)                             # copied (data copy): the copy may never delete them (storage.py)
    made = not os.path.exists(dst)
    os.makedirs(dst, exist_ok=True)
    staged = os.path.join(dst, f".{DB_NAME}.copy{os.getpid()}")
    try:
        copy_catalog(os.path.join(src, DB_NAME), staged)      # (first: no job the catalog names is missing below)
        skip = set(COPY_SKIP) | {"data"}
        n = 0
        for e in sorted(os.listdir(src)):
            if e in skip or ".tmp" in e:
                continue
            a, b = os.path.join(src, e), os.path.join(dst, e)
            if os.path.isdir(a) and not os.path.islink(a):
                shutil.copytree(a, b, symlinks=True)
            else:
                shutil.copy2(a, b, follow_symlinks=False)
            n += 1
        sd = os.path.join(src, "data")
        if data == "copy" and os.path.isdir(sd):
            shutil.copytree(sd, os.path.join(dst, "data"), symlinks=True)
        elif data == "link" and os.path.isdir(sd):
            os.makedirs(os.path.join(dst, "data"))
            for e in sorted(os.listdir(sd)):
                os.symlink(os.path.join(sd, e), os.path.join(dst, "data", e))
        pathmap.replace(staged, os.path.join(dst, DB_NAME))
    except BaseException:
        if made:
            shutil.rmtree(dst, ignore_errors=True)
        else:
            for e in os.listdir(dst):
                p = os.path.join(dst, e)
                shutil.rmtree(p, ignore_errors=True) if os.path.isdir(p) and not os.path.islink(p) else os.remove(p)
        raise
    _copy_entries(src, dst, data, active, log)
    if active:
        from .project import Project
        q = Project(dst)
        for name in active:
            j = q.job(name)
            q.set_status(j, "cancelled", dict(q.summary_of(j), error=f"copied from {src} while it was {j.status}"))
    out = dict(src=src, dst=dst, data=data, entries=n, cancelled=active,
               journal=journal_mode(os.path.join(dst, DB_NAME)))
    log(f"[catalog] {src} copied to {dst} (data: {data}; catalog in the {out['journal']} journal"
        + (f"; {len(active)} active jobs cancelled in the copy" if active else "") + ")")
    return out


def _copy_entries(src: str, dst: str, data: str, active: list, log=print):
    """A copy carries the source's audit chain, which verifies in both projects: each trail records the fork -
    project.copied in the copy (the source and the head of its chain as copied), project.copy_made in the
    source (the copy and that head) - and both heads are anchored again. The copy keeps the source's users
    (.celeris/users.json); the entry says so. Never fails the copy: a trail that cannot be written
    is said in the log."""
    try:
        from . import audit
        from .project import Project
        c = sqlite3.connect(_ro_uri(os.path.join(dst, DB_NAME)), uri=True, timeout=60)
        try:                                       # (the head as copied, read before the copy is opened: opening a
            r = c.execute("SELECT seq, hash FROM audit ORDER BY seq DESC LIMIT 1").fetchone()   # source without a
        except sqlite3.OperationalError:           # trail starts the copy's own chain; a catalog older than the
            r = None                               # trail has no audit table at all)
        finally:
            c.close()
        at = dict(seq=r[0], hash=r[1]) if r else dict(seq=0, hash=audit.GENESIS)
        q = Project(dst, sync_maps=False)
        kept = os.path.isfile(os.path.join(dst, ".celeris", "users.json"))
        if audit.record(q, "project.copied", None, source=src, source_head=at, data=data, cancelled=list(active),
                        users_kept=kept) is None:
            log(f"[catalog] the copy's audit trail could not record that it is a copy of {src}")
        audit.anchor(q, why="project.copied")
        p = Project(src, sync_maps=False)
        if audit.record(p, "project.copy_made", None, copy=dst, head=at, data=data) is None:
            log(f"[catalog] the audit trail of {src} could not record this copy (its catalog may be written from "
                "another machine): the copy's own trail records it")
        else:
            audit.anchor(p, why="project.copy_made")
    except Exception as e:                          # noqa: BLE001 - the copy is made; say why the entries are not
        log(f"[catalog] the copy's audit entries were not written: {type(e).__name__}: {e}")
