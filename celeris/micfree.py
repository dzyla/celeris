# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Free the micrographs of a running chain that every job reading them has finished with (Project -> Compute & storage,
"Free micrographs already picked and extracted"; the Live session's motion option `free_micrographs`).

A MotionCtf job that is running (a Live session's, which runs for the whole session) or that running jobs read cannot
be purged as a whole (Project.purge, storage.purge refuse it), so its micrographs filled the disk until the session
ended. Here one micrograph at a time is freed - its motion-corrected .mrc deleted - once no job may read it again:

  every running / queued / waiting job reading this MotionCtf's micrographs - and every stopped or failed picking /
  Extract job that made something and was not replaced (STOPPED: it resumes where it stopped) - (params micrographs = it, or it among its
  inputs) is either one that records each micrograph it has done (PER_MOVIE_READERS: a picking job - Pick, DeepPick,
  FilamentNet, TemplateMatch - has its picks row, an Extract its chunks row; Extract writes one with 0 particles too),
  and has done this one, or one that reads no micrograph file (NO_FILES: Curate, Starred, Best micrographs read the
  statistics; Polish reads the movies - its track figure skips a freed micrograph -; CtfRefine the particle stacks).
  Any other active reader (ManualPick, ReviewPicks, FilamentPick, Denoise, ExportPicks, ...) keeps every micrograph.
  Its movie must be there (rebuild makes the micrograph again from it), the file in the job's data folder (not an
  imported micrograph, not a link) and no other job's micrograph rows may name it (a ParticleSets stand-in).

What stays: the catalog row (so the job, its followers, Live and a resume count the micrograph as done), the Stats
json, the panel's previews (Preview/<stem>.png, .ps.png, .json: made first when missing), the Regions npz (regionview,
Extract's junk columns), the picks and the particles, the movie. The catalog table `freed` (job_id, movie_id, path,
bytes, time, state) says which; a row counts only while its file is missing (a file made again - add_micrograph
drops the row - or put back is a micrograph like any other).

Readers of the file: pipeline._load_mic and micview._micrograph say "freed - rebuild" (missing_message) instead of a
bare missing file; pipeline._takes leaves a freed micrograph out (reason "freed") of a chain job that has not done it
(a new Pick, a re-extraction); pipeline.verify_tail (resume) keeps a freed micrograph (not made again, its picks and
particles not forgotten); micview.mic_state tells the page, which offers Rebuild.

Rebuild (rebuild): rows set to state "rebuild"; Project.done / pipeline._done_ids then count those micrographs as not
done by the MotionCtf, so a running live MotionCtf makes them again on its next pass, and one that is not running is
queued again as itself (scheduler.queue_rerun: a finished movie job runs on what it lacks; a stopped / failed one
resumes). Its Pick / Extract rows stay (the same movie, the same settings: the same micrograph).
"""
from __future__ import annotations

import json
import os
import time

from . import micstore
from .project import SET_JOBS

PER_MOVIE_READERS = {"Pick": "picks", "DeepPick": "picks", "FilamentNet": "picks", "TemplateMatch": "picks",
                     "Extract": "chunks"}
NO_FILES = ("MotionCtf",) + SET_JOBS + ("Polish", "CtfRefine")
ACTIVE = ("running", "queued", "waiting")
STOPPED = ("failed", "cancelled")             # a stopped / failed picking or Extract job that made something resumes
                                              # where it stopped (scheduler.RESUMABLE; a Live stage's job at its ▶ or
                                              # retry): the micrographs it has not done are kept for it, as for a
                                              # queued one - freed, its resume left them out
BATCH = 100                                   # catalog rows written per transaction (short write locks)


class Freed(FileNotFoundError):
    """A micrograph whose file was freed (missing_message says how to get it back)."""


# ----------------------------------------------------------------------------------------------- what is freed
def _rows(project, job_id: int, state: str | None = None) -> list:
    q = "SELECT movie_id, path, bytes, time, state FROM freed WHERE job_id=?" + (" AND state=?" if state else "")
    try:
        with project._db() as c:
            return c.execute(q, (int(job_id),) + ((state,) if state else ())).fetchall()
    except Exception:                         # noqa: BLE001 - a catalog without the table (an old reader, read-only)
        return []


def freed_ids(project, job, among=None) -> dict:
    """{movie id: state ("freed" / "rebuild")} of a MotionCtf job's micrographs whose files were freed and are still
    missing (among: only these movie ids - a file looked at only for them)."""
    jid = job if isinstance(job, int) else job.id
    want = None if among is None else {int(i) for i in among}
    return {int(m): s for m, p, _, _, s in _rows(project, jid)
            if (want is None or int(m) in want) and not os.path.exists(project.abs(p))}


def rebuild_ids(project, job) -> set:
    """Freed micrographs a rebuild was asked for (and not made yet): not done by their MotionCtf job."""
    jid = job if isinstance(job, int) else job.id
    return {int(m) for m, p, _, _, _ in _rows(project, jid, "rebuild") if not os.path.exists(project.abs(p))}


def freed_counts(project, job) -> dict:
    """{n, bytes, rebuild} of a job's freed micrographs (rows whose files are missing)."""
    n = b = r = 0
    for m, p, nb, _, s in _rows(project, job.id):
        if not os.path.exists(project.abs(p)):
            n += 1
            b += int(nb or 0)
            r += s == "rebuild"
    return dict(n=n, bytes=b, rebuild=r)


def is_freed(project, path: str) -> dict | None:
    """The freed row of a micrograph file (absolute or project-relative path) while the file is missing, else None."""
    p = project.abs(path)
    if os.path.exists(p):
        return None
    try:
        with project._db() as c:
            r = c.execute("SELECT job_id, movie_id, state, time FROM freed WHERE path=? LIMIT 1",
                          (project.rel(p),)).fetchone()
    except Exception:                         # noqa: BLE001
        return None
    return None if r is None else dict(job_id=int(r[0]), movie_id=int(r[1]), state=r[2], time=r[3])


def missing_message(project, path: str, stem: str = "") -> str | None:
    """What to say for a micrograph file that is not there because it was freed (None: not freed)."""
    f = is_freed(project, path)
    if f is None:
        return None
    try:
        name = project.job(f["job_id"]).name
    except (KeyError, ValueError):
        name = f"job {f['job_id']}"
    what = stem or os.path.splitext(os.path.basename(path))[0]
    return (f"micrograph {what} of {name} was freed to save disk space after it was picked and extracted "
            f"({time.strftime('%Y-%m-%d %H:%M', time.localtime(f['time'] or 0))}); "
            + ("its rebuild is queued" if f["state"] == "rebuild" else
               "rebuild it (Project > Compute & storage, or the micrograph panel's Rebuild) to use it again"))


def forget(project, job, movie_ids=None):
    """Drop freed rows (the micrograph made again, or its catalog row forgotten)."""
    try:
        with project._db() as c:
            if movie_ids is None:
                c.execute("DELETE FROM freed WHERE job_id=?", (int(job.id),))
            else:
                c.executemany("DELETE FROM freed WHERE job_id=? AND movie_id=?", [(int(job.id), int(m)) for m in movie_ids])
    except Exception:                         # noqa: BLE001 - an old catalog without the table: nothing to drop
        pass


# ----------------------------------------------------------------------------------------------- what may be freed
def _readers(project, mc, rows) -> tuple[dict, list]:
    """Active jobs reading mc's micrographs: ({job id: (name, table, done movie ids)} of the per-movie ones, [names of
    the ones that keep every micrograph])."""
    from .livesession import pending_failures
    from .scheduler import job_status
    retrying = pending_failures(project, rows)
    per, block = {}, []
    for r in rows.itertuples():
        stopped = r.status in STOPPED and r.type in PER_MOVIE_READERS
        if (r.status not in ACTIVE and not stopped) or int(r.id) == mc.id:
            continue
        try:
            prm = json.loads(r.params) if isinstance(r.params, str) else (r.params or {})
            ins = [int(x) for x in (json.loads(r.inputs) if isinstance(r.inputs, str) else r.inputs or [])]
        except (TypeError, ValueError):
            prm, ins = {}, []
        mic = prm.get("micrographs")
        reads = mc.id in ins or (str(mic).isdigit() and int(mic) == mc.id)
        if not reads or r.type in NO_FILES:
            continue
        if r.type in PER_MOVIE_READERS:
            # A reader still owned by Live can have no rows yet. Its first
            # micrograph must survive a disk wait, retry or temporary release.
            if r.id in retrying or job_status(r) == "suspended":
                stopped = False
            t = PER_MOVIE_READERS[r.type]
            with project._db() as c:
                done = {int(x[0]) for x in c.execute(f"SELECT movie_id FROM {t} WHERE job_id=?", (int(r.id),))}
            if stopped and (not done or prm.get("replaced_by") or prm.get("live_replaced")):
                continue                           # (never ran, or another job took its place: it does not resume)
            per[int(r.id)] = (r.name + (f" ({r.status}: resume or delete it)" if stopped else ""), t, done)
        else:
            block.append(f"{r.name} ({r.status})")
    return per, block


def plan(project, mc, n: int | None = None) -> dict:
    """Which micrographs of MotionCtf mc may be freed now (oldest first; n: at most this many) and why the others
    may not: {job, ids, stems, paths, bytes, n, why: {reason: count}, freed: {n, bytes, rebuild}, readers}."""
    from .project import REBUILDABLE
    mc = project.job(mc)
    if mc.type != "MotionCtf":
        raise ValueError(f"{mc.name} is a {mc.type} job: only a MotionCtf job's micrographs are freed")
    out = dict(job=mc.name, job_id=mc.id, ids=[], stems=[], paths=[], sizes=[], bytes=0, n=0, why={},
               freed=freed_counts(project, mc), readers=[], blocked_by=[])
    why = out["why"]

    def no(reason, k=1):
        why[reason] = why.get(reason, 0) + k
    if mc.type not in REBUILDABLE or mc.params.get("imported") or mc.params.get("from_micrographs") \
            or mc.params.get("made_by") not in (None, mc.id):
        out["refused"] = "its micrographs were imported, not made here: they could not be made again"
        return out
    from .storage import _inner_links, link_refusal, other_project
    if other_project(mc.data_path, project.root):
        out["refused"] = "its data folder is in another project"
        return out
    if linked := link_refusal(project, mc.data_path):  # (a copied project: the folder behind the link is the
        out["refused"] = linked                        # original's - as Project.purge refuses it)
        return out
    if os.path.isdir(mc.data_path) and _inner_links(os.path.join(mc.data_path, "Micrographs")
                                                    if os.path.isdir(os.path.join(mc.data_path, "Micrographs"))
                                                    else mc.data_path):
        out["refused"] = "its micrograph folder holds links to other folders"
        return out
    rows = project.jobs()
    rows = rows[rows["status"] != "deleted"]
    per, block = _readers(project, mc, rows)
    out["readers"] = [f"{nm} ({'picks' if t == 'picks' else 'particles'})" for nm, t, _ in per.values()]
    out["blocked_by"] = block
    with project._db() as c:
        mics = c.execute("SELECT m.movie_id, m.path, v.path, v.stem FROM micrographs m JOIN movies v ON v.id = m.movie_id "
                         "WHERE m.job_id=? ORDER BY m.created, m.movie_id", (mc.id,)).fetchall()
        shared = {r[0] for r in c.execute("SELECT DISTINCT path FROM micrographs WHERE job_id != ? AND path IN "
                                          "(SELECT path FROM micrographs WHERE job_id=?)", (mc.id, mc.id))}
    from .storage import purged_movies
    gone = purged_movies(project)                  # (Best micrographs: purged, their own rules)
    top = os.path.abspath(mc.data_path) + os.sep
    for m, rel, movie, stem in mics:
        m = int(m)
        p = project.abs(rel)
        if not os.path.abspath(p).startswith(top) or os.path.islink(p):
            no("not in its data folder (an imported file)")
            continue
        if not os.path.isfile(p):
            continue                               # freed already, purged, or not there
        if m in gone:
            no("purged on a Best micrographs page")
            continue
        if rel in shared:
            no("another job's micrographs name the same file")
            continue
        if block:
            no("a job that may read any of them is active: " + ", ".join(block[:3]))
            continue
        left = [nm for nm, t, done in per.values() if m not in done]
        if left:
            no(f"not done yet by {', '.join(left[:3])}")
            continue
        mp = project.abs(movie)
        if not os.path.exists(mp):
            no("its movie is not there: it could not be made again")
            continue
        if n is not None and out["n"] >= n:
            continue
        try:
            sz = os.stat(p).st_size
        except OSError:
            continue
        out["ids"].append(m)
        out["stems"].append(stem)
        out["paths"].append(p)
        out["sizes"].append(int(sz))
        out["bytes"] += int(sz)
        out["n"] += 1
    return out


def summary(project, mc) -> dict:
    """The storage card's line of a MotionCtf job: what can be freed now and why the rest cannot, what was freed."""
    p = plan(project, mc)
    return dict(n=p["n"], bytes=p["bytes"], why=p["why"], refused=p.get("refused", ""), freed=p["freed"],
                readers=p["readers"], blocked_by=p["blocked_by"])


# ----------------------------------------------------------------------------------------------- free / rebuild
def _previews(project, mc, stem: str) -> int:
    """The panel's previews of one micrograph, made now when missing (they are made from the file)."""
    from . import micview
    made = 0
    for kind, fn in ((".json", micview._detail), (".ps.png", micview._spectrum_png), (".png", micview._raw_png)):
        if not os.path.exists(micview._preview(project, mc, stem, kind)):
            fn(project, mc, stem)
            made += 1
    return made


def free(project, mc, n: int | None = None, previews: bool = True, by: str = "user", log=print) -> dict:
    """Delete the motion-corrected micrographs plan() allows now (at most n, oldest first) - the previews of the
    micrograph panel made first when missing - and record them in the catalog table `freed`. Returns {freed, bytes,
    previews, failed, why (what was kept and why), left}."""
    from .storage import _not_remote
    _not_remote(project)
    mc = project.job(mc)
    p = plan(project, mc, n=n)
    if p.get("refused"):
        raise ValueError(f"{mc.name}: {p['refused']}")
    done, b, made, failed = 0, 0, 0, []
    now = time.time()
    items = list(zip(p["ids"], p["stems"], p["paths"], p["sizes"]))
    for k in range(0, len(items), BATCH):
        part = []
        for m, stem, path, sz in items[k:k + BATCH]:
            if previews:
                try:
                    made += _previews(project, mc, stem)
                except Exception as e:             # noqa: BLE001 - no preview, no free: the panel would lose it
                    failed.append(dict(stem=stem, error=f"its previews could not be made ({type(e).__name__}: {e})"))
                    continue
            part.append((m, stem, path, sz))
        if not part:
            continue
        with project._db() as c:                   # rows first: a crash before the delete leaves a file that is there
            c.executemany("INSERT OR REPLACE INTO freed (job_id, movie_id, path, bytes, time, state) VALUES (?,?,?,?,?,?)",
                          [(mc.id, m, project.rel(path), sz, now, "freed") for m, _, path, sz in part])
        undo = []
        for m, stem, path, sz in part:
            try:
                os.remove(path)
                done += 1
                b += sz
                try:                               # its compact copy (micstore.py) goes with it: freed means gone
                    b += os.path.getsize(micstore.cache_path(path))
                    os.remove(micstore.cache_path(path))
                except OSError:
                    pass
            except OSError as e:
                undo.append(m)
                failed.append(dict(stem=stem, error=str(e)))
        if undo:
            forget(project, mc, undo)
        _files_freed(project, [path for m, _, path, _ in part if m not in undo])
    left = {k: v for k, v in p["why"].items()}
    from . import audit
    audit.record(project, "data.micrographs_freed", mc, n=done, bytes=b, by=by, previews=made,
                 n_failed=len(failed))
    if done or failed:
        log(f"[free] {mc.name}: {done:,} micrographs freed ({b / 1e9:.2f} GB), {made} previews made"
            + (f", {len(failed)} failed" if failed else ""))
    return dict(job=mc.name, freed=done, bytes=b, previews=made, failed=failed[:20], n_failed=len(failed), why=left,
                total=dict(freed_counts(project, mc)))


def _files_freed(project, paths: list):
    """The checksum rows of freed files: purged (integrity.check does not call them missing)."""
    if not paths:
        return
    from . import integrity
    try:
        with project._db() as c:
            c.executemany("UPDATE files SET status='purged', note='freed (rebuildable from the movie)' WHERE path=?",
                          [(integrity._key(project, p),) for p in paths])
    except Exception:                              # noqa: BLE001 - the files are gone: the rows stay as they were
        pass


def rebuild(project, mc, movie_ids=None, log=print) -> dict:
    """Make freed micrographs again (all, or these movie ids) from their movies with the job's settings: their rows set
    to "rebuild" (not done by the MotionCtf any more), then a running live job makes them on its next pass, and one
    that is not running is queued again as itself. Returns {marked, queued, how}."""
    from .storage import _not_remote
    _not_remote(project)
    mc = project.job(mc)
    if mc.type != "MotionCtf":
        raise ValueError(f"{mc.name} is a {mc.type} job: only a MotionCtf job's micrographs are freed and rebuilt")
    have = freed_ids(project, mc)
    want = set(have) if movie_ids is None else {int(m) for m in movie_ids} & set(have)
    if not want:
        raise ValueError(f"{mc.name}: none of these micrographs was freed" if movie_ids is not None
                         else f"{mc.name} has no freed micrographs")
    paths = project.movies().set_index("id")["path"]
    lost = [m for m in want if m in paths.index and not os.path.exists(
        project.abs(paths[m]))]
    if lost:
        raise ValueError(f"{len(lost)} of these micrographs' movies are not there any more: they cannot be made again")
    if mc.params.get("purged"):
        raise ValueError(f"{mc.name} was purged as a whole: rebuild the job (MCP rebuild_job)")
    with project._db() as c:
        c.executemany("UPDATE freed SET state='rebuild' WHERE job_id=? AND movie_id=?", [(mc.id, m) for m in want])
    mc = project.job(mc.id)
    queued, how = False, ""
    if project.is_running(mc):
        if mc.params.get("live"):
            how = (f"{mc.name} runs live: it makes them again on its next pass"
                   + (" once its stage is resumed (▶)" if mc.params.get("live_paused") else ""))
        else:
            how = f"{mc.name} is running: it makes them again the next time it runs"
    elif mc.status in ("queued", "waiting"):
        how = f"{mc.name} is queued: it makes them again when it runs"
    else:
        from . import livesession, scheduler
        if mc.status == "finished":
            livesession.release(project, mc)       # (a session's job no stage runs any more: not live for ever)
        scheduler.queue_rerun(project, mc)
        queued = True
        how = f"{mc.name} is queued again to make them"
    log(f"[rebuild] {mc.name}: {len(want):,} freed micrographs to make again - {how}")
    from . import audit
    audit.record(project, "data.micrographs_rebuild", mc, n=len(want))
    return dict(job=mc.name, marked=len(want), queued=queued, how=how)


def auto_free(project, mc, cap: int = 200, log=print) -> dict | None:
    """The Live session's `free_micrographs` option, once a tick: free what plan() allows (at most cap a tick, the
    previews made first). None when nothing could be freed."""
    p = plan(project, mc, n=cap)
    if p.get("refused") or not p["n"]:
        return None
    return free(project, mc, n=cap, by="live", log=log)
