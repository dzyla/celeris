# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard endpoints of the MapScore job (mapscore.py), for its page (web/mapscore.js):

    GET  /api/project/mapscore/state?job=                    histograms of the particles' and controls' z, per 2D
                                                             class the counts per bin and its image, default threshold
    GET  /api/project/mapscore/counts?job=&threshold=&drop=  kept / removed at a threshold (drop: 1-based classes,
                                                             comma-separated), controls passing, per micrograph
    GET  /api/project/mapscore/examples?job=&threshold=&lowpass=   particle images either side of the threshold
    POST /api/project/mapscore/keep                          {job, threshold, drop: [..], which: kept | removed,
                                                             label}: the Select job (fills a waiting one)
"""
from __future__ import annotations


def router(project_of, kick=lambda: None):
    """The endpoints, with project_of() giving the open project (webapp's _prj) and kick() waking the queue."""
    from fastapi import APIRouter, Body, HTTPException

    from . import mapscore as ms
    from .figjson import _clean
    from .errorhelp import request_text

    r = APIRouter(prefix="/api/project/mapscore")

    def job_of(name):
        prj = project_of()
        try:
            j = prj.job(name)
        except KeyError as e:
            raise HTTPException(404, str(e))
        if j.type != "MapScore":
            raise HTTPException(400, f"{j.name} is not a MapScore job")
        return prj, j

    def call(fn):
        try:
            return _clean(fn())
        except (ValueError, KeyError, TypeError) as e:
            raise HTTPException(400, request_text(e))  # (errorhelp: what is missing)

    def drops(v) -> list[int]:
        if isinstance(v, (list, tuple)):
            return [int(x) for x in v]
        return [int(x) for x in str(v or "").split(",") if x.strip()]

    def thr(v):
        return None if v in (None, "") else float(v)

    @r.get("/state")
    def state(job: str):
        prj, j = job_of(job)
        return call(lambda: ms.state(prj, j))

    @r.get("/counts")
    def counts(job: str, threshold: str = "", drop: str = ""):
        prj, j = job_of(job)
        return call(lambda: ms.counts(prj, j, thr(threshold), drops(drop)))

    @r.get("/examples")
    def examples(job: str, threshold: str = "", lowpass: float = 20.0, n: int = 8, seed: int = 0):
        prj, j = job_of(job)
        return call(lambda: ms.examples(prj, j, thr(threshold), max(1, min(int(n), 24)), float(lowpass), int(seed)))

    @r.post("/keep")
    def keep(body: dict = Body(...)):
        prj, j = job_of(body.get("job"))
        out = call(lambda: (lambda s: dict(job=s.name, particles=prj.summary_of(s).get("particles")))(
            ms.keep(prj, j, thr(body.get("threshold")), drops(body.get("drop")), body.get("which", "kept"),
                    body.get("label", ""))))
        kick()                                       # jobs queued on a waiting Select can run now
        return out

    return r
