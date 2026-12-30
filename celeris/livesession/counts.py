# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""The Live page's numbers: counts from the catalog, what each stage does or waits for (status). Part of the Live
session (livesession/__init__.py)."""
from __future__ import annotations

import json
import os
import re
import shutil
import time
from types import SimpleNamespace

from ..project import Job, Project
from . import class2d as _class2d
from . import control as _control
from . import gpus as _gpus
from . import jobs as _jobs
from . import movies as _movies
from . import select as _select
from . import state as _state
from . import ticker as _ticker

__all__ = ("_ago", "_blocked_3d", "_collection_row", "_webhook_host", "_count", "_fullest_disk", "DISK_CACHE_S", "_disk_cache", "_extracted_uids", "_filter_row", "_folder", "_gate_row",
           "_helical_hint", "_job_state", "LIMIT_TEXT", "_limits_text", "_live_text", "livebranch_rows", "_net_of_gate", "_rate",
           "_select_row", "_slot_help", "_so_far", "_status", "status", "_tail", "_upstream",)
# (the names this part owns: livesession/__init__.py forwards them)


# ---------------------------------------------------------------------------------------------------- numbers
def _so_far(project: Project, j: Job) -> tuple[int, int]:
    """(micrographs, picks / particles) of a MotionCtf / Pick / ManualPick / Extract job now: its catalog rows, one per
    micrograph as each is done (its summary has the numbers of the end of its last run, refreshed only now and then
    while it runs)."""
    from ..project import PER_MOVIE
    table, col = dict(micrographs=("micrographs", "0"), picks=("picks", "n_kept"),
                      chunks=("chunks", "n"))[PER_MOVIE[j.type]]
    with project._db() as c:
        k, n = c.execute(f"SELECT COUNT(*), COALESCE(SUM({col}), 0) FROM {table} WHERE job_id=?", (j.id,)).fetchone()
    return int(k), int(n)


def _extracted_uids(project: Project, ex: Job):
    """The uids of an Extract job's particles whose micrograph's stack is in the catalog (its chunks row). A job on a
    cluster writes its particle table into the shared folder before the dashboard takes its catalog rows in (every
    poll); a selection holding particles of the micrographs in between gave the next job, which runs on a catalog copy
    made now, particles without a stack (path "nan": its particle loading failed)."""
    import numpy as np
    p = project.table(ex, "particles").read(["uid"])
    with project._db() as c:
        done = [r[0] for r in c.execute("SELECT movie_id FROM chunks WHERE job_id=?", (ex.id,))]
    return p["uid"][np.isin(p["movie"], np.asarray(done, dtype=np.int64))]


def _rate(project: Project, j: Job | None, window_s: float = 900.0) -> float | None:
    """Particles per second the Extract job has added lately (catalog rows of the last window), None if unknown."""
    if j is None:
        return None
    with project._db() as c:
        rows = c.execute("SELECT created, n FROM chunks WHERE job_id=? AND created>? ORDER BY created",
                         (j.id, time.time() - window_s)).fetchall()
    if len(rows) < 2:
        return None
    span = max(rows[-1][0] - rows[0][0], 60.0)
    return sum(r[1] for r in rows[1:]) / span


def _count(project: Project, stage: str, j: Job | None) -> dict:
    """What a stage's job has done: movies / micrographs / picks / particles / classes / resolution."""
    if j is None:
        return {}
    if stage == "import":
        with project._db() as c:
            n = c.execute("SELECT COUNT(*) FROM movies WHERE import_job=?", (j.id,)).fetchone()[0]
        return dict(done=int(n), unit="movies")
    if stage in ("motion", "pick", "extract"):
        if j.type not in set(_state.TYPES[stage]) | set(_state.LIVE_MOVIE) | {"ManualPick", "MergePicks"}:
            return dict(done=0, unit="micrographs")
        k, n = _so_far(project, j)
        return dict(done=k, unit="micrographs", **({"picks": n} if stage == "pick" else
                                                    {"particles": n} if stage == "extract" else {}))
    if stage == "micgate":                       # (status: the passed / rejected counts of gate_numbers)
        return {}
    s = project.summary_of(j)
    if stage == "class2d":
        return dict(done=int(s.get("particles") or 0), unit="particles", classes=s.get("classes"))
    if stage in ("select", "gate"):
        return dict(done=int(s.get("particles") or 0), unit="particles kept", rejected=s.get("rejected"))
    return dict(done=s.get("resolution_solvent_mask_a") or s.get("resolution_a"), unit="Å",
                particles=s.get("particles_used") or s.get("particles"))


def _net_of_gate(project: Project, stage: str, j: Job, row: dict, lc: dict, late: list):
    """The card's headline as the counts line under it: the micrographs picked / extracted before the micrograph gate
    left them out (late) - and their picks / particles - taken off (\"3 micrographs\" over \"2 picked of 3 passed\")."""
    table, col, key = ("picks", "n_kept", "picks") if stage == "pick" else ("chunks", "n", "particles")
    gone = 0
    for i in range(0, len(late), 500):
        part = [int(m) for m in late[i:i + 500]]
        with project._db() as c:
            gone += int(c.execute(f"SELECT COALESCE(SUM({col}), 0) FROM {table} WHERE job_id=? AND movie_id IN "
                                  f"({','.join('?' * len(part))})", (j.id, *part)).fetchone()[0])
    row["done"] = int(lc["done"])
    if row.get(key) is not None:
        row[key] = max(0, int(row[key]) - gone)


def _tail(j: Job, n: int = 8) -> list[str]:
    """The last lines of a job's run log (or of its process's output, which also has a crash's traceback)."""
    from ..scheduler import process_log
    out = []
    for p in (process_log(j), j.log_path):
        try:
            with open(p, errors="replace", encoding="utf-8") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 16384))
                lines = [x.rstrip() for x in f.read().splitlines() if x.strip()]
        except OSError:
            continue
        if lines:
            out = lines[-n:]
            if any("Traceback" in x or "Error" in x for x in lines[-40:]):
                break                            # the process log has the crash: show that one
    return out


def _ago(s: float) -> str:
    s = max(0.0, s)
    return f"{s:.0f} s" if s < 90 else f"{s / 60:.0f} min" if s < 5400 else f"{s / 3600:.1f} h"


def _job_state(project: Project, j: Job, jobs) -> tuple[str | None, str | None]:
    """(stall, error) of a stage's job: queued long with its inputs done, running without log output, failed."""
    now = time.time()
    if j.status == "failed":
        return None, project.summary_of(j).get("error") or "failed"
    if j.status == "cancelled":
        return None, project.summary_of(j).get("error") or "cancelled"
    row = jobs[jobs["id"] == j.id]
    since = float(row["updated"].iloc[0]) if len(row) else now
    if j.status == "queued":
        status = dict(zip(jobs["id"].astype(int), jobs["status"]))
        if all(status.get(i) == "finished" for i in j.inputs) and now - since > _state.STALL_QUEUED_S:
            run = list(jobs[jobs["status"] == "running"]["name"])
            wait = project.summary_of(j).get("gpu_wait")
            return (f"queued for {_ago(now - since)} with its inputs done: "
                    + (f"no GPU free - {wait}" if wait else f"the GPUs run {', '.join(run[:3])}" if run else
                       "nothing runs - is the dashboard's queue on?")), None
    idle = _jobs._is_live(j) and (project.summary_of(j).get("live") or {}).get("state") in ("waiting", "paused", "ending", None)
    if j.status == "running" and not idle:       # (a live job waiting for input writes nothing: not a stall)
        try:
            quiet = now - os.path.getmtime(j.log_path)
        except OSError:
            quiet = 0.0
        if quiet > _state.STALL_SILENT_S:
            return f"running, but its log has not changed for {_ago(quiet)}", None
    return None, None


def _live_text(stage: str, lv: dict, j: Job) -> str:
    """A live movie job's line on its card: what it does now."""
    st = lv.get("state")
    if stage in ("class2d", "refine"):
        if j.params.get("live_paused") or st == "paused":
            return "paused: no new round until ▶ (it keeps its classes / map)"
        return "running: a new round as particles come"
    unit = "movies" if stage == "motion" else "micrographs"
    if j.params.get("live_paused") or st == "paused":
        return f"paused: takes no new {unit} (▶ goes on where it was)"
    if st == "working":
        return f"working on {int(lv.get('todo') or 0):,} new {unit}"
    if st == "gain":                             # (pipeline._live: the MotionCtf's gain estimate holds the chain)
        n, need = int(lv.get("movies") or 0), int(lv.get("need") or 0)
        if lv.get("estimating"):
            what = f"estimating the gain from the {n:,} movies so far"
            return what + ("" if stage == "motion" else " (Motion & CTF): micrographs follow")
        what = f"{n:,} of the {need:,} movies the gain is estimated from are here"    # ("waiting for 17 of the 20
        if stage != "motion":                                                       # movies" read as 17 to come)
            return f"waiting for Motion & CTF's gain estimate ({what})"
        more = max(0, need - n)
        return f"waiting for {more:,} more movie{'s' * (more != 1)}: {what}"
    if st in ("waiting", "ending"):
        last = lv.get("last_new")
        return (("the collection is over: it ends once it has done what came" if st == "ending" else
                 f"caught up - waiting for new {unit}") + (f" (last done {_class2d._ago_txt(last)})" if last else ""))
    return "running"


def _fullest_disk(project: Project, d: dict) -> tuple[float | None, str | None]:
    """(free GB, path) of the fullest disk the session writes to: the project folder's and each stage job's data
    folder (data/NNN may be a link to another disk - its project folder's free space said nothing about it). path is
    None when that disk is the project folder's. Kept DISK_CACHE_S (a page polls every few seconds; on a network file
    system each look costs)."""
    key = tuple(sorted(str(s.get("job")) for s in d["stages"].values() if s.get("job")))
    hit = _disk_cache.get(project.root)
    if hit and hit[0] == key and time.time() - hit[1] < DISK_CACHE_S:
        return hit[2]
    paths = [project.root]
    for s in d["stages"].values():
        if s.get("job"):
            p = os.path.join(project.root, "data", f"{int(s['job']):03d}")
            if os.path.isdir(p):
                paths.append(os.path.realpath(p))
    seen, best = set(), (None, None)
    for p in paths:
        try:
            dev = os.stat(p).st_dev
            if dev in seen:
                continue
            seen.add(dev)
            free = shutil.disk_usage(p).free / 1e9
        except OSError:
            continue
        if best[0] is None or free < best[0]:
            best = (free, None if p == project.root else p)
    _disk_cache[project.root] = (key, time.time(), best)
    return best


DISK_CACHE_S = 30.0
_disk_cache: dict = {}                          # project root -> (stage jobs, when, _fullest_disk's answer)


_folder: dict = {}                              # project root -> what the last tick saw in the Import job's folder


def _helical_hint(project: Project, d: dict, s: dict, j, jobs) -> dict | None:
    """The refine stage of a session of filament segments without a helical symmetry yet: the C1 refinement to find it
    on (the best round, else the stage's finished job) - the Live page offers a HelicalSymmetry on it (with the 2D
    stage's classification as its segments) that queues the helical refinement itself (then_refine auto), unless one
    (or an earlier HelicalSearch) is already there."""
    try:
        ex = d["stages"]["extract"]["job"]
        if not ex or "psi_prior_deg" not in project.table(project.job(ex), "particles").columns:
            return None
        rid = s.get("best") or (j.id if j is not None and (j.status == "finished" or (    # a live one's best
            j.status == "running" and project.summary_of(j).get("resolution_a"))) else None)        # round so far
        if rid is None:
            return dict(text="filament segments: the refinement runs without symmetry (C1); once it has a map, find "
                             "the helical symmetry on it")
        rj = project.job(rid)
        from ..helparams import rise_given          # (a HeteroRefine the stage was given: a rise per class)
        if rise_given(rj.params) or (s.get("options", {}).get("settings") or {}).get(
                "helical_rise_a"):
            return None
        for r in jobs.itertuples():
            if r.type in ("HelicalSymmetry", "HelicalSearch") and r.status not in ("failed", "cancelled", "deleted") and \
                    json.loads(r.params or "{}").get("map") == rj.id:
                return dict(text=f"helical symmetry search {int(r.id):03d} on {rj.name}: {r.status}", search=int(r.id))
        c2 = d["stages"]["class2d"]["job"]            # (the index only when finished: a job waits for its inputs)
        c2 = c2 if c2 and project.job(c2).status == "finished" else None
        return dict(text=f"filament segments refined without symmetry ({rj.name}): find the helical symmetry on its "
                         "map, then refine with it", map=rj.id, index=c2)
    except (KeyError, ValueError, LookupError, OSError, TypeError):
        return None


def status(project: Project) -> dict:
    """The Live page: every stage with its job, state, options and numbers (from the catalog), what it waits for and
    roughly when it runs next, a stall or error (with the job's log tail); the movies' arrival, disk, last tick. One
    catalog connection for all of it (Project.batch: a connection opened per query cost ~60 ms each on a Windows
    drive through WSL - 21 of them, 1.4 s a poll)."""
    from .. import livesta
    from ..livequota import usage
    rev = livesta.kind_rev(project)              # (read before the kind: a change in between leaves the page an older
    if livesta.kind(project) == livesta.KIND:   # revision, its next choice refused - never a new one with the old kind)
        return dict(livesta.status(project), quota=usage(project), kind_rev=rev)
    with project.batch():
        return dict(_status(project), kind="spa", quota=usage(project), kind_rev=rev)


def _slot_help(wait):
    if not wait:
        return ""
    full = any(int(used) >= int(limit) for used, limit in re.findall(r"(\d+) of (\d+) slots used", wait))
    if not full and not re.search(r": project [^;]+ job \d+|no GPU free|GPU \S+ full", wait):
        if "GB free" in wait:
            return ". Stop a stage to free GPU memory."
        return ""
    return ". Raise Live → Jobs per GPU if memory permits, or stop a stage to free a slot."


def _status(project: Project) -> dict:
    from ..jobspec import key_of
    from ..jobs import registry
    from ..scheduler import input_status, live_waiting_for
    d = _state.load(project)
    jobs = project.jobs()
    status = input_status(project, jobs)
    from .. import lanes
    cluster_forms = _movies._cluster_forms()           # the forms' prefill: only with cluster lanes in the user's lanes.yaml
    if cluster_forms:
        from ..cluster import long_lane
        default = lanes.default_lane(project) or lanes.LOCAL
        view = SimpleNamespace(p=project, st=d["stages"])
        view.job = lambda k: _ticker._Tick.job(view, k)
        selected = _select._selection(view) if d.get("route") != "template" else None
    out = []
    prev = None
    gate: dict = {}
    now = time.time()
    from ..review import project_gate
    review_gate = project_gate(project)
    # (livereview._warn) with the gate on, the stages' flags are its pauses: the Live nodes' (and the template route's)
    # stay warnings
    shown = [f for f in d["review"].get("flags") or () if isinstance(f, dict) and (
        not review_gate or d.get("route") == "template" or str(f.get("stage") or "").startswith("node:"))]
    nodes_ = d.get("branches") if isinstance(d.get("branches"), dict) else {}

    def _node_paused(f) -> bool:                 # a node's flag with the gate on is its pause (livereview._node_gate):
        st_ = str(f.get("stage") or "")          # the page says so instead of "a warning"
        b_ = nodes_.get(st_[5:]) if st_.startswith("node:") else None
        return isinstance(b_, dict) and bool(b_.get("review_paused")) and f.get("key") in (b_.get("review_keys") or ())
    shown = [dict(f, paused=True) if _node_paused(f) else f for f in shown]
    flags = {f.get("stage"): f for f in shown}
    for k in _state._stages(d):
        s = d["stages"][k]
        j = _state._stage_job(project, s)
        c = _count(project, k, j)
        row = dict(stage=k, name=_state.NAMES[k], types=list(_state.TYPES[k]), state=s["state"], auto=s["auto"],
                   options=s["options"], help={o: _state.HELP.get(o, "") for o in s["options"]},
                   job=j.name if j else None, job_type=j.type if j else None, job_status=j.status if j else None,
                   key=None, why=s.get("why"), eta_s=s.get("eta_at") and max(0.0, s["eta_at"] - now),
                   pending=s.get("pending") if not s["auto"] else None, error=s.get("error"), stall=None, **c)
        if cluster_forms:
            lane = s["options"].get("lane") or default
            if (j.type if j else _state.TYPES[k][0]) in lanes.LOCAL_ONLY:
                lane = lanes.LOCAL
            form = row["form"] = dict(lane=lane if isinstance(lane, dict) else dict(name=lane))
            if k == "class2d":
                form["stream"] = s["options"]["continuous"] and long_lane(project, form["lane"])  # (batches: no)
                if (ex := d["stages"]["extract"]["job"]) and _movies.running_live_extract(project, dict(particles=ex)):
                    form["particles"] = ex      # (else the stage's settings: its first continuous job's, as before)
            elif k in ("pick", "extract"):
                form["follow"] = True
            elif selected and k in ("abinitio", "refine"):
                form["class2d" if k == "abinitio" else "particles"] = selected.id
                start = s.get("best") or d["stages"]["abinitio"]["job"]
                if k == "refine" and status.get(start) == "finished":
                    form.update(poses=start, reference=start)
        if d.get("route") == "template":
            row["template_route"] = True
            if k == "pick":
                row["types"] = ["TemplateMatch"]
            if k == "refine":
                row["types"] = ["Refine3D"]
                row["help"].update(min_particles="Start with this many particles in a reconstruction.",
                                   grow="Refine again when the number of particles grows by this factor.",
                                   min_final="Minimum particle count for a first round at the end of collection. Zero starts on whatever "
                                             "the last selection holds.")
            if k == "reconstruct":
                row["help"].update(sym="Point group. Leave blank to use the template picker’s symmetry.",
                                   min_fit="Minimum template match score (z). Zero keeps every extracted match.",
                                   pose_defocus="Use each match’s best defocus plane.",
                                   step="New extracted particles before the next reconstruction.",
                                   every_s="With new particles, run after this interval. Zero turns off the timer.")
        if s.get("job") and j is None and (k == "import" or k in _state.MOVIE_STAGES):   # (later stages make their own)
            row["why"] = f"its job {int(s['job']):03d} was deleted: choose another"
        if flags.get(k):                                  # a "may be wrong" check flagged the result this stage
            row["flag"] = dict(text=flags[k]["text"], job=flags[k]["name"],     # uses: a warning, the stage goes on
                               reasons=[r.get("text") for r in flags[k].get("reasons") or ()])
        if s.get("gave_up"):
            row["stall"] = s["gave_up"]
        elif k == "pick" and s.get("merge_gave_up"):      # (the pickers' merge job failed for good: _merge_tick)
            row["stall"] = s["merge_gave_up"]
        if s["state"] == "running" and (s.get("gave_up") or s.get("merge_gave_up") or s.get("also_gave_up")):
            row["retry"] = True                           # (its job is not started again until ▶: the card's ▶ takes
                                                          # the press though the stage reads running - set_stage clears it)
        elif s.get("stall") and (s["state"] == "running" or s.get("review_paused")):   # (the tick's: a wait that
            row["stall"] = s["stall"]                     # cannot end by itself; paused for review: livereview)
        if j is not None and j.status != "finished" and s.get("prev") and k not in ("motion", "pick", "extract"):
            try:
                pj = project.job(s["prev"])
                row["last"] = dict(job=pj.name, **_count(project, k, pj))
            except (KeyError, ValueError, LookupError):
                pass
        if k in ("refine", "reconstruct") and s.get("best") and s.get("best") != (j.id if j else None):
            try:                                 # the best map so far, when the stage's job is not it
                bj = project.job(s["best"])
                row["last"] = dict(job=bj.name + " (best)", **_count(project, k, bj))
            except (KeyError, ValueError, LookupError):
                pass
        if k == "refine" and (s.get("old_best") or {}).get("kept", True) and s.get("old_best"):   # (restarted from a
            # new ab initio map: the earlier refinement's best
            try:                                 # stays the session's map until the new one is better, refine.py)
                bj = project.job(int(s["old_best"]["job"]))
                if bj.status != "deleted":
                    row["last"] = dict(_count(project, k, bj), job=bj.name + " (best, from the earlier map)",
                                       done=s["old_best"].get("res_a"))
            except (KeyError, ValueError, LookupError, TypeError):
                pass
        if j is not None:
            js = project.summary_of(j)
            row["key"] = key_of(j.type, js, registry())
            if j.status == "cancelled" and j.params.get("live_replaced"):   # (not "failed: stopped by the user")
                row["key"] = "stopped by the session: the job before it in the session was replaced"
            elif j.status == "cancelled" and j.params.get("live_regate"):
                row["key"] = "stopped by the session to take the micrograph gate: it goes on"
            elif j.status == "cancelled" and j.params.get("live_restart"):
                row["key"] = "stopped by the session to take its new settings: it goes on from its next item"
            elif j.status == "cancelled" and j.params.get("live_yield"):
                where = "in host memory" if j.params.get("live_yield_mem") else "on its GPU"
                row["key"] = (f"made room {where} for a job of the session: goes on from its best round when the "
                              "next round is due" if j.type == "Refine3D" else
                              f"made room {where} for a job of the session: goes on once particles come")
            if k in ("abinitio", "refine", "reconstruct") and not row.get("warn"):
                from ..symalign import frame_warning_of   # (a group imposed in a weak symmetry frame: the job's
                if w := frame_warning_of(js):            # warning on the card too)
                    row["warn"] = w
            if j.type == "MotionCtf":                # the fixed-pattern check / estimated gain (gainest.py)
                from ..pipeline import gain_line
                row["gain"] = gain_line(js, j.params)
                acq = [w for w in js.get("warnings") or [] if isinstance(w, str) and
                       w.startswith(("apix ", "the movies recorded "))]    # (pipeline.apix_check / dose_mismatch:
                if acq and not row.get("warn"):          # a wrong pixel size or dose spoils every later result -
                    row["warn"] = " · ".join(acq)        # said on the card, not only on the job's page)
            if j.status == "cancelled" and j.params.get("live_yield") and j.type in _state.LIVE_MOVIE:
                row["yielded"] = True
                row["key"] = "released the GPU between passes, resumes when new data arrives"
            row["resumable"] = j.type in _state.RESUMABLE and j.status in ("failed", "cancelled") and not row.get("yielded")
            row["follow"] = bool(j.params.get("follow"))
            if s.get("catchup"):                 # every item again with new settings (livestream.py)
                try:
                    cj = project.job(int(s["catchup"]))
                    row["catchup"] = dict(id=cj.id, name=cj.name, status=cj.status, left=s.get("catchup_left"),
                                          done=_count(project, k, cj).get("done", 0))
                except (KeyError, ValueError, LookupError):
                    pass
            if j.params.get("live_revisions"):   # new settings from an item on (livestream: new items from now on)
                row["revisions"] = j.params["live_revisions"][-5:]
            if k == "pick" and (s.get("options") or {}).get("also"):   # more pickers, merged (_merge_tick)
                ms = _control._merge_members(project, s)
                mj = next((x for x in ms if x.type == "MergePicks"), None)
                row["merge"] = dict(
                    pickers=[dict(id=x.id, name=x.name, status=x.status, done=_count(project, "pick", x).get("done", 0))
                             for x in ms if x.type != "MergePicks"],
                    job=mj.id if mj is not None else None, name=mj.name if mj is not None else None,
                    status=mj.status if mj is not None else None,
                    picks=int(project.summary_of(mj).get("picks") or project.pick_table(mj)["n_kept"].sum())
                    if mj is not None and len(project.pick_table(mj)) else 0,
                    rule=s["options"].get("merge_rule"), min_sources=s["options"].get("merge_min_sources"))
            if js.get("follows") and j.status == "running" and js.get("follows_status") == "running":
                try:
                    ft = project.job(js["follows"]).type
                except (KeyError, ValueError, LookupError):
                    ft = None
                row["beside"] = dict(job=js["follows"], done=js.get("follows_done"), total=js.get("follows_total"),
                                     type=ft)
            elif j.status == "queued" and j.params.get("follow") and k in ("pick", "extract"):
                up = _control._follow_on(project, k, j)
                if up is not None:              # (waits for a GPU, or for its input's first micrograph)
                    row["why"] = row["why"] or (f"starts beside {up.name} (running) when a GPU is free"
                                                + (f": {js['gpu_wait']}" if js.get("gpu_wait") else ""))
            from ..cluster import CAP_WAIT
            if j.status == "queued" and str(js.get("gpu_wait") or "").startswith(CAP_WAIT):
                row["why"] = js["gpu_wait"]            # (its cluster lane's daily limit of submissions: cluster.under_cap)
            elif j.status == "queued" and js.get("gpu_wait") and js["gpu_wait"] not in (row["why"] or ""):   # (every GPU held by other jobs or
                row["why"] = f"{j.name} queued for a GPU: {js['gpu_wait']}"      # programs: the motion card said
                                                                                  # nothing)
            if j.status == "queued" and _jobs._is_live(j) and (need := live_waiting_for(j, status, project)):
                key, src = need
                up = _state._stage_job(project, {"job": src})
                row["why"] = f"waiting for {key} from {up.name if up else src} ({status.get(src, 'missing')})"
            elif j.status == "queued" and _jobs._local(j) and js.get("gpu_wait"):
                row["why"] += _slot_help(js["gpu_wait"])
            cl = _jobs._cluster_row(project, j, js, now)
            if cl:
                row["cluster"] = cl
            if j.status == "running" and s["state"] == "stopped" and s.get("stop_failed"):
                row["why"] = row["stall"] = s["stop_failed"]       # (the stop was refused: not "ends within seconds")
                row["stop_failed"] = True                          # (Stop all asks this stage again: live.js)
            elif j.status == "running" and s["state"] == "stopped":
                row["why"] = f"stopping: {j.name} ends within a few seconds" if (
                    j.params.get("live_stop") or float(j.params.get("run_started") or 0) <= float(
                        s.get("stopped_at") or 0)) else row["why"]
            elif j.status == "running" and j.params.get("run_live") is False and k in _state.MOVIE_STAGES:
                row["why"] = (f"{j.name} runs as an ordinary job (it was started before the session took it): it does "
                              "the movies it had and ends, and the session starts it again live for the ones that "
                              "came since - pause has no hold on it until then")
            if _jobs._is_live(j) and not row["why"]:    # a job that keeps running: what it does now
                lv = js.get("live") or {}
                last = lv.get("last_new") or lv.get("round_t")
                row["live"] = dict(state=lv.get("state") if j.status == "running" else j.status,
                                   round=lv.get("round") or lv.get("rounds"), since_s=lv.get("since") and now - lv["since"],
                                   last_s=last and now - last, paused=bool(j.params.get("live_paused")),
                                   ending=bool(j.params.get("live_end")))
                if j.status == "running" and not row["why"]:
                    row["why"] = _live_text(k, lv, j)
            stall, err = _job_state(project, j, jobs)
            row["stall"] = row["stall"] or stall
            if err and j.status == "failed":
                row["error"] = err
                row["log_tail"] = _tail(j)
            elif err and j.status == "cancelled":
                row["why"] = row["why"] or err
        if k == "refine" and not row.get("template_route"):
            hint = _helical_hint(project, d, s, j, jobs)
            if hint:
                row["helical"] = hint
        if k == "micgate":
            _gate_row(project, d, row, j)
        if k == "select" and j is not None and j.status == "waiting":    # (no "0 particles kept": the choice is yours)
            row.update(done=None, choose=j.name, rule=s["options"].get("rule"))
        if k == "select":
            _select_row(project, d, row, j)
        if k == "pick" and j is not None:
            from .. import pickthreshold as pt
            if j.type in pt.TYPES:               # the card's threshold editor
                row["limits"] = dict(pt.values(j), pending=pt.pending(j), kind=pt.kind(j),
                                     text=pt._text(pt.values(j)))
        if k == "refine" and s.get("reextract_ask"):
            row["reextract_ask"] = s["reextract_ask"]
        if k == "extract":
            row["reextract"] = s.get("reextract")
            row["reextracted"] = s.get("reextracted")
            if j is not None and js.get("steep_planes_warning"):    # (pipeline.steep_record: a lost tilt verdict)
                row["steep"] = js["steep_planes_warning"]
        if k == "gate":
            _filter_row(project, d, row)
        if k in ("motion", "pick", "extract") and prev is not None and prev.get("done") is not None and c:
            left = int(gate.get("rejected_unpicked" if k == "pick" else "picked_rejected_unextracted") or 0) \
                if k in ("pick", "extract") else 0          # (what the gate left out is not waiting)
            row["waiting"] = max(0, int(prev["done"] or 0) - left - int(c.get("done") or 0))
            if row["waiting"] and j is not None:     # by its own rules: what its gate / the panel's limits leave out,
                pv = _movies._pending(project, j, int(c.get("done") or 0), int(prev["done"] or 0))   # purged, unreadable
                if pv is not None:                   # ones are not waiting - the card says how many and why
                    from ..pipeline import left_out_text
                    row["waiting"] = pv["todo"]
                    row["left_out"] = left_out_text(pv) or None
            if j is not None and j.status in ("running", "queued"):
                row["pending"] = None               # its job is on them now (one adopted as it runs: all its movies)
            elif row["waiting"] and (s["state"] != "running" or not s["auto"]) and j is not None:
                row["stall"] = row["stall"] or (f"{row['waiting']} waiting: the stage is "
                                                f"{s['state'] if s['state'] != 'running' else 'on auto off'}")
        if k in ("motion", "pick", "extract") and j is not None:    # its numbers in the user's terms: done of what
            from .. import pipeline as pl                            # its gate passes, made, left out and why
            if j.type in pl.VERB:
                pv = _movies._pending(project, j, int(c.get("done") or 0) if c else 0,
                              int((prev or {}).get("done") or 0))
                lc = pl.live_counts(project, j, pv=pv) if pv is not None else None
                if lc is not None:
                    late = lc.pop("late_ids", None) or []
                    row["counts"] = lc
                    if late and k in ("pick", "extract"):
                        _net_of_gate(project, k, j, row, lc, late)
        for key in ("why", "stall"):                 # a GPU wait's times (gpulock: {t:...}) as durations
            if "{t:" in str(row.get(key) or ""):
                from ..gpulock import format_wait
                row[key] = format_wait(row[key])
        if k == "motion" and j is not None and j.params.get("changed_movies"):
            n_ch = len(j.params["changed_movies"])
            row["why"] = ((row.get("why") or "") + f" ({n_ch} movie file{'s' * (n_ch > 1)} changed after "
                          "processing: not made again - see the events)").strip()
        if k in ("motion", "pick") and j is not None:
            from ..livepreview import attach
            attach(project, row, j)
        out.append(row)
        if k == "micgate":
            gate = row.pop("_numbers", {})
            continue                                 # (the pick stage's input is the motion stage's micrographs)
        prev = c
    _upstream(out)
    if d.get("route") != "template":
        _blocked_3d(out)
    imp = next((r for r in out if r["stage"] == "import"), {})
    with project._db() as c:
        last = c.execute("SELECT MAX(added), COUNT(*) FROM movies").fetchone()
        recent, first = c.execute("SELECT COUNT(*), MIN(added) FROM movies WHERE added>?", (now - 900,)).fetchone()
    f = _folder.get(project.root, {})
    movies = dict(total=int(last[1] or 0), last_s=None if last[0] is None else now - float(last[0]),
                  per_min=round((recent - 1) / max(1.0, (now - first) / 60), 2) if recent and recent > 1 else 0.0,
                  growing=f.get("growing", []),
                  skipped=f.get("skipped", []), unreadable=f.get("unreadable", []), folder=f.get("files"), newest_file_s=None if not f.get("newest") else
                  now - f["newest"], duplicates=list(d["stages"]["import"].get("duplicates") or []))
    collection = _collection_row(d["stages"]["import"], movies)
    if imp and imp.get("state") == "running" and collection["text"]:
        imp["why"] = collection["text"]
    if imp and f.get("missing") and f.get("imp") == d["stages"]["import"].get("job"):   # (the stage's Import now)
        imp["warn"] = f["missing"]
        movies["missing"] = f["missing"]
    elif imp and f.get("elsewhere") and f.get("imp") == d["stages"]["import"].get("job"):
        imp["warn"] = _ticker.of_other_imports(f["elsewhere"])    # (another Import job's movies: not taken in here)
        movies["elsewhere"] = dict(f["elsewhere"])
    disk, disk_path = _fullest_disk(project, d)
    ex = next(r for r in out if r["stage"] == "extract")
    gpu_warning = None
    if d.get("jobs_per_gpu"):
        from ..scheduler import queue_gpus
        try:
            if d["jobs_per_gpu"] > _gpus._fits(queue_gpus()):
                gpu_warning = (f"Each job may get less than {_gpus.SHARE_MIN_GB:g} GB of GPU memory. "
                               "Choose Auto or fewer jobs per GPU if motion correction fails.")
        except ValueError:                       # invalid GPU list: the queue reports it
            pass
    from .. import livegraph
    return dict(stages=out, route=d.get("route", "classical"), kind_rev=int(d.get("kind_rev") or 0),
                jobs_per_gpu=d.get("jobs_per_gpu", 0),
                graph=livegraph.build(out, d.get("route", "classical"), livegraph.positions(d)),
                gpu_yield=d["gpu_yield"], gpu_warning=gpu_warning, rounds=d.get("rounds", "chain"),
                nodes=livebranch_rows(project, d, now),
                attention=[i for i in d.get("attention") or () if isinstance(i, dict)],     # (notify.py)
                webhook=_webhook_host(d),
                events=d["events"][:40], movies=movies, disk_free_gb=disk, collection=collection,
                review=dict(d["review"], gate=review_gate, flags=shown),
                low_disk=disk is not None and disk < _state.LOW_DISK_GB, disk_path=disk_path,
                particles_per_min=d["stages"]["extract"].get("rate"),
                ticked_s=None if not d.get("ticked") else now - d["ticked"],
                tick_error=_state.tick_error(project.root, now),
                running=any(d["stages"][k]["state"] == "running" for k in _state._stages(d)))


def _webhook_host(d: dict) -> str | None:
    """The host of the session's webhook (notify.set_webhook), or None: the page shows it, never the whole address
    (its path may hold a token)."""
    from .notify import _host
    return _host((d.get("notify") or {}).get("webhook"))


def _collection_row(si: dict, movies: dict) -> dict:
    """Where the collection stands (select._collection_over, movies._paused_note): collecting, paused (no new movie
    for pause_after_s: nothing made final), finishing (Collection finished pressed, the last movies being taken in) or
    over (by Collection finished, or by end_after_s without a movie); the import card's line."""
    o = si.get("options") or {}
    end = float(o.get("end_after_s") or 0)
    last = movies.get("last_s")
    if si.get("over"):
        state, text = "over", ("the collection is over (Collection finished)" if si.get("finished") else
                               f"the collection is over: no new movie for {_ago(last or 0)}")
    elif si.get("finished"):
        state, text = "finishing", ("Collection finished: the collection ends once the last movies have been taken "
                                    "in")
    elif si.get("paused") and last is not None:
        state, text = "paused", (f"no new movie for {_ago(last)}: paused, nothing is made final - press Collection "
                                 f"finished when the collection is done (it ends by itself after {_ago(end)} without "
                                 "a movie)")
    else:
        state, text = "collecting", None
    return dict(state=state, text=text, finished_at=si.get("finished"), quiet_s=last,
                pause_after_s=o.get("pause_after_s"), end_after_s=end)


def _filter_row(project: Project, d: dict, row: dict):
    """The particle filter's card: its rules (editable on the card), and what passed it in the 2D stage's last
    round (the round's summary `gate`: passed of how many) - a change applies from the next round on."""
    o = d["stages"]["gate"]["options"]
    row["rules"] = list(o.get("rules") or [])
    row["regions_n"] = len(o.get("regions") or [])
    row["invert"] = bool(o.get("invert"))
    c2 = _state._stage_job(project, d["stages"]["class2d"])
    if c2 is not None and c2.type == "Class2D":
        sc = project.summary_of(c2)
        g = sc.get("gate") or {}
        if g:
            row["last_round"] = dict(job=c2.name, round=sc.get("round"), passed=g.get("passed"), of=g.get("of"),
                                     rules=g.get("rules") or [])


def _select_row(project: Project, d: dict, row: dict, sel: Job | None):
    """The select stage's card and its gallery on the Live page: the 2D stage's job and its newest round, the classes
    chosen for that round (yours, or carried forward from your last choice: carried_from), per round what was kept
    (rounds: the session's selections of this 2D job, newest first)."""
    c2 = _state._stage_job(project, d["stages"]["class2d"])
    if c2 is None or c2.type != "Class2D":
        return
    sc = project.summary_of(c2)
    rnd = int(sc.get("round") or 0) or None
    g = dict(class2d=c2.name, round=rnd, live=_jobs._is_live(c2), classes=len(sc.get("table") or []) or None)
    if sel is not None and int(sel.params.get("source") or 0) == c2.id:
        g.update(select=sel.name, status=sel.status, select_round=sel.params.get("source_round"),
                 chosen=[int(x) for x in sel.params.get("classes") or []] if sel.status == "finished" else None,
                 carried=bool(sel.params.get("carried_from")), carried_round=sel.params.get("carried_round"),
                 how=sel.params.get("carried_how"))
        if sel.params.get("moved_to_round"):
            g["moved"] = {k: sel.params.get(k) for k in ("chosen_round", "chosen_classes", "moved_to_round",
                                                          "moved_classes", "moved_how")}
        if g["carried"]:
            own = _select._own_choice(project, sel)
            if own.id != sel.id:
                g["carried_from"] = own.name
                g["carried_round"] = own.params.get("chosen_round") or own.params.get("source_round")
    rows = project.jobs("Select")
    hist = []
    for r in rows.sort_values("id", ascending=False).itertuples():
        if r.status != "finished":
            continue
        try:
            pr = json.loads(r.params or "{}")
        except (TypeError, ValueError):
            continue
        if int(pr.get("source") or 0) != c2.id or pr.get("rejected_of"):
            continue
        hist.append(dict(job=str(r.name), round=pr.get("source_round"), classes=len(pr.get("classes") or []),
                         particles=int((project.summary_of(project.job(int(r.id))) or {}).get("particles") or 0),
                         carried=bool(pr.get("carried_from")),
                         by=("carried" if pr.get("carried_from") else "you" if pr.get("live_hand") or not
                             str(r.label or "").startswith("live_of") else "rule")))
        if len(hist) >= 8:
            break
    g["rounds"] = hist
    row["gallery"] = g
    if d["stages"]["select"]["state"] == "stopped" and rnd and not row.get("why"):
        row["why"] = (f"stopped: ▶ selects the classes of every round of {c2.name} (round {rnd} is done) by the rule "
                      f"{d['stages']['select']['options'].get('rule')}")


LIMIT_TEXT = {"ctf_fit_a": ("CTF fit", "Å"), "defocus_a": ("defocus", "Å"), "astigmatism_a": ("astigmatism", "Å"),
              "phase_shift_deg": ("phase shift", "°"),
              "ctf_score": ("CTF score", ""), "ctf_tilt_deg": ("CTF tilt", "°"), "drift_a": ("drift", "Å"),
              "local_rms_a": ("local motion", "Å"), "ice_a": ("ice", "Å"), "ice_ring": ("water ring", "%")}


def _limits_text(lim: dict) -> list[str]:
    """The panel's limits in words ("CTF fit ≤ 8 Å", "defocus 3,000–40,000 Å")."""
    out = []
    for c, (lo, hi) in lim.items():
        if c == "ctf_failed":                        # (curate drop_failed_ctf: a rule, not a range)
            if hi is not None:
                out.append("failed CTF fits left out")
            continue
        name, unit = LIMIT_TEXT.get(c, (c, ""))
        f = lambda v: f"{v:,.0f}" if abs(v) >= 100 else f"{v:g}"          # noqa: E731
        u = f" {unit}" if unit and unit != "%" else unit
        if lo is not None and hi is not None:
            out.append(f"{name} {f(lo)}–{f(hi)}{u}")
        elif hi is not None:
            out.append(f"{name} ≤ {f(hi)}{u}")
        elif lo is not None:
            out.append(f"{name} ≥ {f(lo)}{u}")
    return out


def _gate_row(project: Project, d: dict, row: dict, g: Job | None):
    """The micrograph gate's card: passed of made, left out (by the limits / by hand), the limits it judges by, what
    was picked before it left a micrograph out. row["_numbers"]: gate_numbers for the pick / extract rows."""
    from ..pipeline import gate_of
    mc = _state._stage_job(project, d["stages"]["motion"])
    pk = _state._stage_job(project, d["stages"]["pick"])
    ex = _state._stage_job(project, d["stages"]["extract"])
    row["about"] = _state.HELP["micgate"]
    row["motion_job"] = mc.name if mc is not None else None
    applied = gate_of(project, [pk]) if pk is not None else None
    row["applied"] = applied is not None and g is not None and applied.id == g.id
    if g is None or mc is None:
        return
    n = _control.gate_numbers(project, g, mc, pk, ex if ex is not None and pk is not None
                     and int(ex.params.get("picks") or 0) == pk.id else None)
    row["_numbers"] = n if row["applied"] else {}
    if not n:
        return
    row.update(done=n["passed"], unit=f"of {n['micrographs']:,} micrographs pass", rejected=n["rejected"],
               micrographs=n["micrographs"])
    from .. import curate as cu
    if cu.is_panel(g):
        ps = cu.panel_summary(project, g)
        row["limits"] = _limits_text(ps["limits"])
        row["rejected_by"] = ps["rejected_by"]
        row["by_hand"] = dict(kept=ps["kept_by_you"], left_out=ps["rejected_by_you"])
        row["flagged"], row["flag_note"] = ps.get("flagged") or {}, ps.get("flag_note") or ""
        row.update({k: ps[k] for k in ("ctf_failed_by", "ctf_failed_note") if ps.get(k)})
        row["panel"] = True
    elif g.type == "Curate" and g.status == "finished":
        gs = project.summary_of(g)
        row["limits"] = _limits_text({c: v for c, v in (gs.get("limits") or {}).items() if v != [None, None]})
        row["rejected_by"] = gs.get("rejected_by") or {}
        row["by_hand"] = dict(kept=int(gs.get("kept_by_you") or 0), left_out=int(gs.get("rejected_by_you") or 0))
        row["flagged"] = gs.get("flagged") or {}         # (kept, counted: curate.FLAGS)
        row["flag_note"] = gs.get("flag_note") or ""
        row.update({k: gs[k] for k in ("ctf_failed_by", "ctf_failed_note") if gs.get(k)})
    if g.type == "Curate":                       # the card's editor: the limits as settings, editable at any time
        row["mode"] = str(g.params.get("mode") or "review")
        row["editable"] = cu.is_live(g) or cu.is_panel(g)
        try:
            row["settings"] = cu.current_settings(project, g)
        except (KeyError, ValueError, LookupError):
            pass
        if g.params.get("live") and g.status == "finished":
            row["live"] = dict(state="judging", paused=d["stages"]["micgate"].get("state") == "paused")
    if n.get("picked_rejected") and row["applied"]:       # (the gate off: nothing of this happens)
        row["late"] = (f"{n['picked_rejected']:,} micrograph{'s' * (n['picked_rejected'] > 1)} picked before the limits "
                       "left them out: " + (f"{n['extracted_rejected']:,} extracted - their particles are left out of "
                                            "the next 2D rounds" if n.get("extracted_rejected") else "")
                       + ("; " if n.get("extracted_rejected") and n.get("picked_rejected_unextracted") else "")
                       + (f"{n['picked_rejected_unextracted']:,} not extracted" if n.get("picked_rejected_unextracted")
                          else ""))
    if pk is not None and not row["applied"] and d["stages"]["micgate"].get("state") in ("running", "paused"):
        row["why"] = row.get("why") or f"{pk.name} does not take the gate yet (the next look gives it)"


def _blocked_3d(rows: list):
    """Select, ab initio and refine waiting on a stage before them that stalled (the user must act there) say so on
    their own card ("waiting for Ab initio: ...") instead of their usual wait line; the stall stays with that stage."""
    by = {r["stage"]: r for r in rows}
    for k, u in (("select", "class2d"), ("abinitio", "select"), ("refine", "abinitio")):
        r, up = by[k], by[u]
        if r.get("stall") or r.get("error") or r.get("job_status") in ("running", "queued", "waiting"):
            continue
        reason = up.get("stall") or (up.get("why") if up.get("blocked_by") else None)
        if reason and str(r.get("why") or "").startswith("waiting for"):
            r["why"] = f"waiting for {_state.NAMES[u]}: {reason}"
            r["blocked_by"] = up.get("blocked_by") or u


def _upstream(rows: list):
    """A stage whose job has nothing to do because the stage before it waits for the user, failed or was stopped says
    so (an Extract following a Pick that waits for its particle size read "caught up - waiting for new micrographs";
    2D "the first round at 20,000 particles (0 now)")."""
    by = {r["stage"]: r for r in rows}
    for k, u in (("pick", "motion"), ("extract", "pick"), ("class2d", "extract")):
        if k not in by:
            continue
        r, up = by[k], by[u]
        if not r.get("job") or not up.get("job") or r.get("error") or r.get("job_status") in ("failed", "cancelled"):
            continue
        stuck = up.get("job_status") in ("waiting", "failed", "cancelled") or (
            up.get("job_type") == "ManualPick" and up.get("job_status") == "queued") or (
            up.get("stall") and up.get("job_status") != "running")
        idle = r.get("job_status") in ("queued", "waiting") or (r.get("live") or {}).get("state") in (
            "waiting", None, "running", "queued")
        if stuck and idle and not up.get("yielded"):
            reason = up.get("error") or up.get("stall") or up.get("why") or up.get("job_status")
            if "killed for lack of memory" in str(up.get("stall") or ""):   # (its retry's wait, not the kill's text
                reason = up["stall"]                                          # "the process ended without finishing")
            r["why"] = f"waiting for {up['job']}: {reason}"
            r["blocked_by"] = up["stage"]


def livebranch_rows(project: Project, d: dict, now: float) -> list:
    """The Live nodes for the page's Now / Next / Needs you line: id, title, state, why, eta_s, stall, the newest
    round's name and status."""
    from .. import livebranch as B
    out = []
    bs = B._all(d)

    def stage_of(b, seen=()):                    # the stage its rounds hang off (a node on a node: that node's)
        for v in (b.get("inputs") or {}).values():
            for r in B._refs_of(v):
                if isinstance(r, dict) and r.get("stage"):
                    return r["stage"]
                if isinstance(r, dict) and r.get("branch") in bs and r["branch"] not in seen:
                    k = stage_of(bs[r["branch"]], (*seen, r["branch"]))
                    if k:
                        return k
        return None
    for bid, b in sorted(bs.items(), key=lambda kv: int(kv[0][1:]) if B.is_branch(kv[0]) else 0):
        if not B.is_branch(bid) or not isinstance(b, dict):
            continue
        last = B._last(project, b)
        try:                                     # (None: the node takes no pose round - no switch on its line)
            during = bool((b.get("trigger") or {}).get("during_collection")) \
                if B.pose_refusal(b["type"], b.get("inputs")) is None else None
        except (KeyError, ValueError):
            during = None
        out.append(dict(id=bid, title=B._title(b), state=b.get("state"), why=b.get("error") or b.get("why") or "",
                        during=during,
                        stage=stage_of(b), trigger=B.trigger_text(b.get("trigger") or {}),
                        eta_s=b.get("eta_at") and max(0.0, float(b["eta_at"]) - now), stall=b.get("stall"),
                        round=last.name if last is not None else None,
                        round_status=last.status if last is not None else None,
                        review_paused=bool(b.get("review_paused"))))
    return out
