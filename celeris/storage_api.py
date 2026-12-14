# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard endpoints of the project's storage (storage.py), for Project -> Compute & storage, "Project storage"
(web/storage.js):

    GET  /api/project/storage            the last measurement and its progress, and "op": the clean-up running or last
                                         run (storage.op_state; never walks the project: polls read it)
    POST /api/project/storage/measure    measure now, on a thread (one at a time per project); returns the state
    POST /api/project/storage/purge      {jobs: [..], background}: Project.purge of each (MotionCtf / Extract, rebuildable)
    POST /api/project/storage/free/plan  {job}: what micfree.free would free now of a MotionCtf job (counts, why not)
    POST /api/project/storage/free       {job, n}: free at most n of its micrographs every reader has done (micfree)
    POST /api/project/storage/rebuild_mics {job, movies (ids; none: all)}: freed micrographs made again (micfree)
    POST /api/project/storage/caches     {jobs: [..] | null, background}: the dashboard's cache files of these jobs (null: all)
    POST /api/project/storage/delete     {jobs: [..], background}: failed / stopped jobs no other job uses, moved to Trash/
    POST /api/project/storage/clear/plan {jobs: [..]}: what clearing them would move (clearing.plan; a dry run)
    POST /api/project/storage/clear      {jobs, confirm (the plan's files), delete}: clearing.clear
    POST /api/project/storage/restore    {job}: a cleared job's files back from the Trash
    POST /api/project/storage/rerun      {job, chain, confirm, as_new}: a cleared job queued to run again (run_again)
    GET  /api/project/storage/job?job=   a job page's clear state (clearing.job_state: one catalog read)
    POST /api/project/storage/trash/empty {confirm (entries), names}: the Trash deleted for good
    GET  /api/project/storage/claim      the explicit claim's plan (storage.claim_plan: linked folders, what it would do)
    POST /api/project/storage/claim/forget {forget: [paths typed]}: earlier places dropped (storage.forget_earlier)
    POST /api/project/storage/claim      {confirm (to_mark, + to_remark with re_mark), re_mark}: those folders marked

Purge, caches and delete run as the project's one clean-up at a time on a thread (storage.start_op): with background
true the request answers at once and the card follows the progress through GET; without it the request waits, as
before. Each action measures again afterwards (folders that did not change are not read again).
"""
from __future__ import annotations


def json_flag(body: dict, key: str, default: bool = False) -> bool:
    """A request's yes / no value: a JSON boolean, or absent / null for the default. Anything else is refused (400)
    before the request does anything: bool("false") is True, and these flags choose permanent deletion."""
    v = body.get(key)
    if v is None:
        return default
    if not isinstance(v, bool):
        from fastapi import HTTPException
        raise HTTPException(400, f"{key}: true or false (a JSON boolean), not {v!r}")
    return v


def job_ref(x, what: str = "jobs"):
    """One job reference of a request: a whole number (int, a float with no fraction, digits) or a name. Anything else
    - true / false (int(True) is job 1), 3.9 (int() made it job 3), null, a list, an empty string - is refused (400):
    a destructive request must never act on a job other than the one written."""
    import math
    from fastapi import HTTPException
    if isinstance(x, bool) or x is None:
        raise HTTPException(400, f"{what}: a job number or name, not {x!r}")
    if isinstance(x, int):
        return x
    if isinstance(x, float):
        if math.isfinite(x) and x.is_integer() and abs(x) < 2 ** 53:
            return int(x)
        raise HTTPException(400, f"{what}: a job number or name, not {x!r}")
    if isinstance(x, str) and x.strip():
        return int(x) if x.isdigit() else x
    raise HTTPException(400, f"{what}: a job number or name, not {x!r}")


def router(project_of, kick=lambda: None, scope=None):
    """The endpoints, with project_of() giving the open project (webapp's _prj); kick() wakes the job list."""
    from fastapi import APIRouter, Body, HTTPException

    from . import storage

    r = APIRouter(prefix="/api/project/storage")

    def _jobs(body: dict, allow_all: bool = False):
        js = body.get("jobs")
        if js is None and allow_all:
            return None
        if not isinstance(js, list) or not js:
            raise HTTPException(400, "jobs: a list of job numbers or names")
        return [job_ref(x) for x in js]          # (every one checked before any job is touched)

    @r.get("")
    def state():
        return storage.state(project_of().root)

    @r.post("/measure")
    def measure():
        return storage.measure(project_of())

    def _op(kind: str, jobs, body: dict):
        """A clean-up (storage.start_op): background true (the card) answers at once with its progress, which GET
        /api/project/storage then carries as "op"; otherwise the request waits for it and answers as before (results,
        and the measurement started after it). 409 while another clean-up of the project runs."""
        prj = project_of()
        bg = json_flag(body, "background")
        try:
            st = storage.start_op(prj, kind, jobs, wait=not bg, on_end=kick)
        except storage.OpBusy as e:
            raise HTTPException(409, str(e))
        if bg:
            return dict(op=st, state=storage.state(prj.root))
        if st["status"] == "failed":
            raise HTTPException(500, st["error"])
        return dict(**st["result"], op=st, state=storage.state(prj.root))

    @r.post("/purge")
    def purge(body: dict = Body(...)):
        return _op("purge", _jobs(body), body)

    from . import micfree, webtasks

    def _free_job(body: dict):
        j = body.get("job")
        if j is None or j == "":
            raise HTTPException(400, "job: a MotionCtf job's number or name")
        return job_ref(j, "job")

    def _plan_out(p: dict) -> dict:                  # (no per-micrograph lists: thousands of paths for nothing)
        return {k: v for k, v in p.items() if k not in ("ids", "stems", "paths", "sizes")}

    @r.post("/free/plan")
    def free_plan(body: dict = Body(...)):
        prj = project_of()
        try:
            return _plan_out(micfree.plan(prj, _free_job(body)))
        except (ValueError, KeyError) as e:
            raise HTTPException(400, str(e).strip("'\""))

    @r.post("/free")
    @webtasks.endpoint(what="freeing micrographs", changes=True, scope=scope)
    def free(body: dict = Body(...)):
        """At most n (the number the page showed: more may have become free since) of the oldest micrographs every
        job reading them has done; the panel's previews made first where missing."""
        prj = project_of()
        n = body.get("n")
        try:
            out = micfree.free(prj, _free_job(body), n=None if n in (None, "") else max(0, int(n)))
        except (ValueError, KeyError, PermissionError) as e:
            raise HTTPException(400, str(e).strip("'\""))
        kick()
        return dict(**out, state=storage.measure(prj))

    @r.post("/rebuild_mics")
    def rebuild_mics(body: dict = Body(...)):
        prj = project_of()
        mv = body.get("movies")
        try:
            out = micfree.rebuild(prj, _free_job(body), [int(m) for m in mv] if isinstance(mv, list) else None)
        except (ValueError, KeyError, PermissionError) as e:
            raise HTTPException(400, str(e).strip("'\""))
        kick()
        return dict(**out, state=storage.measure(prj))

    @r.post("/caches")
    def caches(body: dict = Body(...)):
        """jobs: a list, or null for every job - said in a JSON body (a POST without one cleared every job's caches,
        and a page on another site can send that without a preflight)."""
        prj = project_of()
        if "jobs" not in body:
            raise HTTPException(400, "jobs: a list of job numbers or names, or null for every job")
        jobs = _jobs(body, allow_all=True)
        try:
            for x in jobs or ():                     # (each one known before anything is removed)
                storage._job(prj, x)
        except ValueError as e:
            raise HTTPException(400, str(e))
        return _op("caches", jobs, body)

    @r.post("/delete")
    def delete(body: dict = Body(...)):
        return _op("delete", _jobs(body), body)

    from . import clearing

    def _err(fn):
        try:
            return fn()
        except (ValueError, KeyError, PermissionError) as e:
            raise HTTPException(400, str(e).strip("'\""))

    @r.post("/clear/plan")
    def clear_plan(body: dict = Body(...)):
        return _err(lambda: clearing.plan(project_of(), _jobs(body)))

    @r.post("/clear")
    def clear(body: dict = Body(...)):
        prj = project_of()
        delete = json_flag(body, "delete")
        out = _err(lambda: clearing.clear(prj, _jobs(body), body.get("confirm"), delete=delete))
        kick()
        return dict(**out, state=storage.measure(prj))

    @r.post("/restore")
    def restore(body: dict = Body(...)):
        prj = project_of()
        out = _err(lambda: clearing.restore(prj, job_ref(body.get("job"), "job")))
        kick()
        return dict(**out, state=storage.measure(prj))

    @r.post("/rerun")
    def rerun(body: dict = Body(...)):
        prj = project_of()
        chain, confirm, as_new = (json_flag(body, k) for k in ("chain", "confirm", "as_new"))
        out = _err(lambda: clearing.run_again(prj, job_ref(body.get("job"), "job"), chain=chain, confirm=confirm, as_new=as_new))
        kick()
        return out

    @r.get("/job")
    def job_state(job: str):
        return _err(lambda: clearing.job_state(project_of(), job))

    @r.post("/trash/empty")
    def empty(body: dict = Body(...)):
        prj = project_of()
        names = body.get("names")
        out = _err(lambda: clearing.empty_trash(prj, body.get("confirm"), names if isinstance(names, list) else None))
        kick()
        return dict(**out, state=storage.measure(prj))

    @r.get("/claim")
    def claim_plan():
        return storage.claim_plan(project_of())

    @r.post("/claim/forget")
    def claim_forget(body: dict = Body(...)):
        prj = project_of()
        _err(lambda: storage.forget_earlier(prj, body.get("forget")))
        return dict(**storage.claim_plan(prj), state=storage.measure(prj))

    @r.post("/claim")
    def claim(body: dict = Body(...)):
        prj = project_of()
        out = _err(lambda: storage.claim_storage(prj, body.get("confirm"), re_mark=body.get("re_mark") is True))
        return dict(**out, state=storage.measure(prj))

    return r
