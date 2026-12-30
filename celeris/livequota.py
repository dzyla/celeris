# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""The Live session's GPU quota: the session's jobs never use
more than the user set, whatever the machine has free.

  gpus          this machine's GPU numbers the session may use ([]: every GPU of the queue)
  max_gpus      at most this many of them at once (0: as many as `gpus` holds); once the session's running jobs hold
                that many cards, its other jobs share those cards (jobs_per_gpu) or wait
  cluster_jobs  at most this many of the session's jobs at once on other machines (cluster and ssh lanes; 0: no cap)

Kept in live.json `quota` (single particles and STA alike). A job is the session's when it carries the param
`live_session` (stamped on every job a tick or a stage change makes: `making`) or is a running / paused stage's job
(one the user chose for a stage). scheduler.claim_job narrows a session job's GPU pool by `narrow`; cluster.submit_ready
holds a session job back by `cluster_room`; livesession.gpu_share and livesta.share count `gpu_count` cards."""
from __future__ import annotations

import json
import time
from contextlib import contextmanager

from .project import Job, Project

KEY = "live_session"
DEFAULT = dict(gpus=[], max_gpus=0, cluster_jobs=0)
MAX_COUNT = 256


def _raw(project: Project) -> dict:
    from .livesession import path
    try:
        with open(path(project), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def clean(q) -> dict:
    """A quota as given (API, live.json) checked: gpus a list of distinct GPU numbers >= 0, the counts whole numbers
    >= 0. Raises ValueError with what is wrong."""
    q = dict(q or {})
    unknown = sorted(set(q) - set(DEFAULT))
    if unknown:
        raise ValueError(f"no quota setting {', '.join(unknown)} (gpus, max_gpus, cluster_jobs)")
    gpus = q.get("gpus", [])
    if gpus is None or gpus == "":
        gpus = []
    if isinstance(gpus, str):
        gpus = [x for x in gpus.replace(" ", "").split(",") if x]
    out_g = []
    for g in gpus:
        if isinstance(g, bool) or not ((isinstance(g, int) and g >= 0) or (isinstance(g, str) and g.strip().isdigit())):
            raise ValueError(f"quota gpus: {g!r} is not a GPU number")
        i = int(g)
        if i not in out_g:
            out_g.append(i)
    out = dict(gpus=sorted(out_g))
    for k in ("max_gpus", "cluster_jobs"):
        v = q.get(k, 0)
        try:
            n = int(v or 0)
        except (TypeError, ValueError):
            raise ValueError(f"quota {k}: {v!r} is not a whole number") from None
        if isinstance(v, bool) or (isinstance(v, float) and v != n) or n < 0 or n > MAX_COUNT:
            raise ValueError(f"quota {k}: {v!r} must be a whole number from 0 to {MAX_COUNT}")
        out[k] = n
    return out


def get(project: Project) -> dict:
    """The session's quota (DEFAULT when none is set or live.json is unreadable)."""
    try:
        return clean((_raw(project).get("quota")))
    except ValueError:
        return dict(DEFAULT)


def limited(q: dict) -> bool:
    return bool(q["gpus"] or q["max_gpus"] or q["cluster_jobs"])


def set_quota(project: Project, **values) -> dict:
    """Change the quota (only the keys given); returns it. Jobs running keep their GPUs; the quota applies to every
    session job that claims GPUs from now on."""
    from . import livesession as L
    with L._locked(project):
        d = L.load(project) if _raw(project).get("kind", "spa") != "sta" else _raw(project)
        q = clean(dict(get(project), **values))
        d["quota"] = q
        L.event(d, "GPU quota: " + text(q))
        L.save(project, d)
    from . import audit                                  # (who changed it and when, kept with the project's trail)
    audit.record(project, "live.quota_changed", None, gpus=q["gpus"], max_gpus=q["max_gpus"],
                 cluster_jobs=q["cluster_jobs"])
    return q


def text(q: dict) -> str:
    parts = [("GPU " + ", ".join(map(str, q["gpus"]))) if q["gpus"] else "any GPU"]
    if q["max_gpus"]:
        parts.append(f"at most {q['max_gpus']} at once")
    if q["cluster_jobs"]:
        parts.append(f"at most {q['cluster_jobs']} jobs elsewhere at once")
    return ", ".join(parts)


# ------------------------------------------------------------------------------------------------- membership
@contextmanager
def making(kind: str = "spa"):
    """Every job this thread makes inside is a session job (param live_session)."""
    from .project import new_job_params
    with new_job_params(**{KEY: kind}):
        yield


def stage_job_ids(project: Project, d: dict | None = None) -> set:
    d = _raw(project) if d is None else d
    out = set()
    for s in (d.get("stages") or {}).values():
        if not (isinstance(s, dict) and s.get("state") in ("running", "paused")):
            continue
        out |= {int(i) for i in [s.get("job"), s.get("merge_job"), s.get("catchup"),
                                 *((s.get("options") or {}).get("also") or [])] if i}
    return out


def member(project: Project, j: Job, d: dict | None = None) -> bool:
    return bool(j.params.get(KEY)) or j.id in stage_job_ids(project, d)


def _members(project: Project, d: dict, statuses, since: float = 0.0) -> list[Job]:
    """The session's jobs with one of these statuses (since: a status other than running only when the job was
    updated after this time)."""
    ids = stage_job_ids(project, d)
    rows = project.jobs()
    out = []
    for r in rows[rows["status"].isin(statuses)].itertuples():
        jid = int(r.id)
        if since and r.status != "running" and float(r.updated or 0) < since:
            continue
        if jid in ids or f'"{KEY}"' in (r.params or ""):
            j = project.job(jid)
            if member(project, j, d):
                out.append(j)
    return out


def held_gpus(project: Project, d: dict | None = None, but: int | None = None) -> set:
    """The GPUs of this machine the session's jobs hold: their run_gpus while running, and after a stop / end while
    their process has not exited yet (it still holds the card's memory: scheduler.gpus_in_use's rule). Not a job on the
    CPU or elsewhere."""
    from .scheduler import _job_process_alive
    d = _raw(project) if d is None else d
    out = set()
    for j in _members(project, d, ("running", "finished", "failed", "cancelled", "stopped", "queued"),
                      since=time.time() - 3600):
        if j.id == but or j.params.get("run_device") in ("cpu", "cluster") or not j.params.get("run_gpus"):
            continue
        if j.status != "running" and not (j.params.get("run_pid") and _job_process_alive(project, j.params)):
            continue
        out.update(int(g) for g in (j.params.get("run_gpus") or []))
    return out


# ------------------------------------------------------------------------------------------------- enforcement
def allowed(q: dict, pool) -> list[int]:
    """The queue's GPUs the quota lets the session use at all."""
    return [g for g in pool if not q["gpus"] or g in q["gpus"]]


def gpu_count(project: Project | None, pool) -> int:
    """How many cards the session's jobs spread over: the queue's, narrowed by the quota (gpu_share's and
    livesta.share's count)."""
    n = len(pool)
    if project is None:
        return n
    q = get(project)
    if not limited(q):
        return n
    a = allowed(q, pool)
    n = len(a) if q["gpus"] else n
    if q["max_gpus"]:
        n = min(n, q["max_gpus"])
    return max(1, n)


def never_placed(project: Project, job, q: dict | None = None) -> str | None:
    """Why the session's GPU quota can never place this job, whatever else runs - its gpus setting names a GPU outside
    the quota's, or asks for more GPUs than max_gpus -, or None. job: a Job, or anything with its type and params (a
    node's round before it is made: livebranch refuses it then, and a queued one never holds the chain of rounds)."""
    q = get(project) if q is None else q
    if not limited(q):
        return None
    from .scheduler import job_count, job_gpus
    want = job_gpus(job)
    if want is not None and q["gpus"] and not set(want) <= set(q["gpus"]):
        return (f"session GPU quota: it asks for GPU {','.join(map(str, want))}; the session may use GPU "
                f"{','.join(map(str, q['gpus']))}")
    cap = min(int(q["max_gpus"] or 0) or 10 ** 6, len(q["gpus"] or ()) or 10 ** 6)   # (max_gpus, or the GPUs named)
    if cap < 10 ** 6:
        asks = len(set(want)) if want is not None else (job_count(job) or 1)   # ("all": what the quota leaves, capper)
        if asks > cap:                               # (never placed: said, and no cards kept for it - claim_job)
            return (f"session GPU quota: it asks for {asks} GPUs; the session may use {cap} at once: "
                    "change its gpus setting or the quota")
    return None


def narrow(project: Project, job: Job, pool) -> tuple[list[int], str | None]:
    """The part of `pool` a job may take GPUs from under the quota, and the reason when that is none of it (the job
    waits, its gpu_wait says why). A job not of the session, or no quota: pool as it is."""
    pool = list(pool)
    d = _raw(project)
    q = get(project)
    if not limited(q) or not member(project, job, d):
        return pool, None
    a = allowed(q, pool)
    from .scheduler import job_gpus
    want = job_gpus(job)
    never = never_placed(project, job, q)
    if never:
        return [], never
    if not a:
        return [], f"session GPU quota: GPU {','.join(map(str, q['gpus']))} not in this queue"
    if q["max_gpus"]:
        held = held_gpus(project, d, but=job.id)
        if len(held) >= q["max_gpus"]:
            on = [g for g in a if g in held]
            if not on:
                return [], f"session GPU quota: {len(held)} of {q['max_gpus']} GPUs in use"
            a = on
            if want is not None and not set(want) <= set(on):
                return [], (f"session GPU quota: {len(held)} of {q['max_gpus']} GPUs in use (GPU "
                            f"{','.join(map(str, sorted(held)))}); it asks for GPU {','.join(map(str, want))}")
    return a, None


def capper(project: Project, job: Job):
    """A function trimming a placement to the quota (read now, applied under the ledger's gate without reading
    anything): the cards the session holds first, then at most max_gpus - held new ones (a job taking every idle GPU,
    gpus "all", gets no more than the quota leaves). None stays None; a job asking for a number of GPUs that the trim
    leaves short gets None (it waits). No quota on max_gpus or not a session job: the placement as it is."""
    q = get(project)
    if not q["max_gpus"] or not member(project, job):
        return lambda gpus: gpus
    held = held_gpus(project, but=job.id)
    room = max(0, q["max_gpus"] - len(held))
    from .scheduler import job_count, job_gpus
    named = job_gpus(job) is not None
    k = None if named else job_count(job)

    def trim(gpus):
        if gpus is None:
            return None
        new = [g for g in gpus if g not in held][:room]
        out = [g for g in gpus if g in held or g in new]
        if not out or (k is not None and len(out) < k) or (named and out != list(gpus)):
            return None                              # (named GPUs: all of them or none)
        return out
    trim.held, trim.room = held, room                # (scheduler.place_in_quota: other placements to try)
    return trim


def elsewhere(project: Project, d: dict | None = None) -> list[Job]:
    """The session's jobs running or submitted off this machine (a cluster or ssh lane)."""
    from .cluster import lane_of
    d = _raw(project) if d is None else d
    return [j for j in _members(project, d, ("running",))
            if j.params.get("run_device") == "cluster" or lane_of(j) is not None]


def submissions(jobs) -> set:
    """One entry per submission to another machine: a movie chain or a packed submission is one cluster job however
    many catalog jobs it runs (cluster_id; before the cluster has answered, the job itself)."""
    return {(j.params.get("cluster_lane"), j.params["cluster_id"]) if j.params.get("cluster_id") else ("job", j.id)
            for j in jobs}


def cluster_room(project: Project, job: Job) -> str | None:
    """None when a session job may be submitted to a lane now; else why it waits (the quota's cluster_jobs)."""
    q = get(project)
    if not q["cluster_jobs"]:
        return None
    d = _raw(project)
    if not member(project, job, d):
        return None
    n = len(submissions([j for j in elsewhere(project, d) if j.id != job.id]))
    if n >= q["cluster_jobs"]:
        return f"session quota: {n} of {q['cluster_jobs']} jobs on other machines"
    return None


def usage(project: Project) -> dict:
    """The Live page's header: the quota, the cards the session holds now and its jobs elsewhere."""
    q = get(project)
    d = _raw(project)
    try:
        held = sorted(held_gpus(project, d))
        away = len(submissions(elsewhere(project, d)))
    except Exception:                                # noqa: BLE001 - a catalog being written: the quota alone
        held, away = [], 0
    return dict(quota=q, text=text(q), limited=limited(q), held=held, elsewhere=away)

