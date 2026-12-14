# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard endpoints of the Best micrographs page (bestmics.py, web/bestmics.js):

    GET  /api/project/bestmics?job=              the page's data: summary, columns (one list per column, rows in movie
                                                 order), ranking, cumulative good particles, the line, the measured
                                                 ladder, the feature report and suggestion, the set, quarantines
    GET  /api/project/bestmics/plan?job=&below=&outside=&n=&min_good=&raw=
                                                 the purge's dry run (nothing moves)
    POST /api/project/bestmics/set               {job, n, min_good?}: the set at n (in place, or a new job) -> {job}
    POST /api/project/bestmics/subset            {job, n?, min_good?}: a Select of the good particles there -> {job}
    POST /api/project/bestmics/refine            {job, n?, min_good?}: that Select + a queued Refine3D
    POST /api/project/bestmics/curate            {job, mode?}: a Curate job with the suggested limits, queued
    POST /api/project/bestmics/gate              {job}: the suggested limits as the Live session's gate rules
    POST /api/project/bestmics/purge             {job, confirm, below?, outside?, n?, min_good?, raw?}: move the files to
                                                 a quarantine (confirm = the number of micrographs, typed)
    GET  /api/project/purged                     every quarantine
    POST /api/project/purged/restore             {tag}
    POST /api/project/purged/empty               {tag, confirm}: delete what a quarantine holds (confirm = files held)

Every path starts with /api/project, so webapp's which_project middleware guards it (the request's project) like the others.
"""
from __future__ import annotations

import os


def _bool(v) -> bool:
    return str(v).lower() in ("1", "true", "yes", "on")


def router(project_of, kick=lambda: None):
    from fastapi import APIRouter, Body, HTTPException

    from . import bestmics as bm
    from . import storage as sg
    from .figjson import _clean

    r = APIRouter()
    cache: dict = {}

    def bad(fn):
        try:
            return fn()
        except (ValueError, KeyError, TypeError, PermissionError, FileExistsError) as e:
            raise HTTPException(400, str(e).strip("'\""))

    def _job(prj, ref):
        j = bad(lambda: prj.job(ref))
        if j.type != "BestMicrographs":
            raise HTTPException(400, f"{j.name} is not a Best micrographs job")
        return j

    @r.get("/api/project/bestmics")
    def page(job: str):
        prj = project_of()
        j = _job(prj, job)
        if j.status != "finished":
            return dict(job=j.name, status=j.status, summary=prj.summary_of(j))
        stamp = []
        for name in (bm.DATA, bm.SET):
            p = j.find(name)
            stamp.append(os.stat(p).st_mtime_ns if p else 0)
        stamp.append(os.path.getmtime(os.path.join(j.path, "summary.json")) if os.path.exists(os.path.join(j.path, "summary.json")) else 0)
        key = (prj.root, j.id)
        hit = cache.get(key)
        if hit is None or hit[0] != stamp:
            d = bad(lambda: bm.data_of(j))
            ids = set(bm._set_data(j)["movie_ids"]) if j.find(bm.SET) else set()
            mids = d["columns"]["movie_id"]
            d["in_set"] = [m in ids for m in mids]
            sug = d.get("suggestion") or {}
            if sug.get("kept_ids"):
                keep = set(sug["kept_ids"])
                sug["kept"] = [m in keep for m in mids]
                del sug["kept_ids"]
            out = _clean(dict(job=j.name, id=j.id, status=j.status, params=j.params, **d))
            if len(cache) > 6:
                cache.clear()
            cache[key] = hit = (stamp, out)
        out = dict(hit[1], summary=prj.summary_of(j), quarantines=sg.quarantines(prj),
                   purged=sorted(sg.purged_movies(prj)), users=bm._started_users(prj, j))
        return out

    @r.get("/api/project/bestmics/plan")
    def plan(job: str, below: int | None = None, outside: str = "", n: int | None = None, min_good: int | None = None,
             raw: str = ""):
        prj = project_of()
        j = _job(prj, job)
        return _clean(bad(lambda: bm.purge_plan(prj, j, below, _bool(outside) if outside else None, n, min_good,
                                                raw=_bool(raw))))

    @r.post("/api/project/bestmics/set")
    def set_n(body: dict = Body(...)):
        prj = project_of()
        j = _job(prj, body.get("job"))
        out = bad(lambda: bm.set_choice(prj, j, int(body.get("n", 0)), body.get("min_good")))
        return dict(job=out.name, id=out.id, new=out.id != j.id, summary=prj.summary_of(out))

    @r.post("/api/project/bestmics/subset")
    def subset(body: dict = Body(...)):
        prj = project_of()
        j = _job(prj, body.get("job"))
        sel = bad(lambda: bm.subset(prj, j, body.get("n"), body.get("min_good")))
        return dict(job=sel.name, id=sel.id, particles=int(prj.summary_of(sel).get("particles") or 0))

    @r.post("/api/project/bestmics/refine")
    def refine(body: dict = Body(...)):
        prj = project_of()
        j = _job(prj, body.get("job"))
        out = bad(lambda: bm.refine(prj, j, body.get("n"), body.get("min_good")))
        kick()
        return out

    @r.post("/api/project/bestmics/curate")
    def curate(body: dict = Body(...)):
        prj = project_of()
        j = _job(prj, body.get("job"))
        out = bad(lambda: bm.curate_from_features(prj, j, body.get("mode") or "review"))
        kick()
        return out

    @r.post("/api/project/bestmics/gate")
    def gate(body: dict = Body(...)):
        prj = project_of()
        j = _job(prj, body.get("job"))
        return bad(lambda: bm.live_gate(prj, j))

    @r.post("/api/project/bestmics/purge")
    def purge(body: dict = Body(...)):
        from .storage_api import json_flag
        raw = json_flag(body, "raw")                    # (the raw movies: never from a string such as "false")
        outside = json_flag(body, "outside", None)      # (None: the job's own purge_outside)
        prj = project_of()
        j = _job(prj, body.get("job"))
        if body.get("confirm") in (None, ""):
            raise HTTPException(400, "type the number of micrographs to purge to confirm")
        return _clean(bad(lambda: bm.purge(prj, j, body["confirm"], body.get("below"), outside,
                                           body.get("n"), body.get("min_good"), raw=raw)))

    @r.get("/api/project/purged")
    def purged():
        return dict(quarantines=sg.quarantines(project_of()))

    @r.post("/api/project/purged/restore")
    def restore(body: dict = Body(...)):
        return bad(lambda: sg.restore(project_of(), str(body.get("tag") or "")))

    @r.post("/api/project/purged/empty")
    def empty(body: dict = Body(...)):
        if body.get("confirm") in (None, ""):
            raise HTTPException(400, "type the number of files held to confirm")
        return bad(lambda: sg.empty_quarantine(project_of(), str(body.get("tag") or ""), body["confirm"]))

    return r
