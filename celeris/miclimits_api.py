# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard endpoints of the micrograph panel's limits (miclimits.py), for web/miclimits.js:

    GET  /api/project/miclimits?job=          limits, where each came from, hand verdicts, shown inputs, defaults
    POST /api/project/miclimits               {job, limits: {column: [lo, hi]}, source: {column: typed | selection},
                                              hand: {stem: keep}, shown: [column]}: saved for the job's MotionCtf job
    POST /api/project/miclimits/review        {job, label}: a Curate job (mode review) with the saved limits and hand
                                              verdicts
"""
from __future__ import annotations


def router(project_of, kick=lambda: None):
    """The endpoints, with project_of() giving the open project (webapp's _prj) and kick() waking the queue."""
    from fastapi import APIRouter, Body, HTTPException

    from . import miclimits as ml
    from .figjson import _clean

    r = APIRouter(prefix="/api/project/miclimits")

    def call(fn):
        try:
            return _clean(fn())
        except KeyError as e:
            raise HTTPException(404, str(e))
        except (ValueError, TypeError) as e:
            raise HTTPException(400, str(e))

    @r.get("")
    def get(job: str):
        prj = project_of()
        return call(lambda: ml.state(prj, job))

    @r.post("")
    def post(body: dict = Body(...)):
        prj = project_of()
        return call(lambda: ml.save(prj, body.get("job"), body.get("limits"), body.get("hand"), body.get("shown"),
                                    body.get("source")))

    @r.post("/review")
    def review(body: dict = Body(...)):
        prj = project_of()
        out = call(lambda: (lambda j: dict(job=j.name, status=j.status))(
            ml.review_job(prj, body.get("job"), body.get("label") or "")))
        kick()
        return out

    return r
