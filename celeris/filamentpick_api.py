# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard endpoints of the FilamentPick job (filamentpick.py), for its page (web/filamentpick.js):

    GET  /api/project/filamentpick/state?job=          every micrograph (segments, filaments, drawn, traced, own
                                                       threshold, rejected / seen), the threshold, score range, totals
    GET  /api/project/filamentpick/mic?job=&stem=      one micrograph: pixel size, shape, display binning, the traced
                                                       filaments (id, points, score, kept by the input) and the edits
    POST /api/project/filamentpick/edit                {job, stem, edit: {fil, off, on, th, reject, seen}}: saved as
                                                       the user goes; returns the drawn filaments' segments
    POST /api/project/filamentpick/preview             {job, points}: the segments of one drawn filament
    POST /api/project/filamentpick/threshold           {job, threshold (null: the traces job's own), clear?}
    POST /api/project/filamentpick/confirm             {job}: the picks table written, the job finished
    POST /api/project/filamentpick/reopen              {job}: back to waiting (no job has used it yet)

The micrograph image is the dashboard's /api/project/micraw.png (micview.raw_png).
"""
from __future__ import annotations

import os


def router(project_of, kick=lambda: None):
    """The endpoints, with project_of() giving the open project (webapp's _prj) and kick() waking the queue."""
    from fastapi import APIRouter, Body, HTTPException

    from . import filamentpick as fp
    from .figjson import _clean
    from .errorhelp import request_text

    r = APIRouter(prefix="/api/project/filamentpick")

    def job_of(name):
        prj = project_of()
        try:
            j = prj.job(name)
        except KeyError as e:
            raise HTTPException(404, str(e))
        if j.type != "FilamentPick":
            raise HTTPException(400, f"{j.name} is not a Pick filaments by hand job")
        return prj, j

    def call(fn):
        try:
            return _clean(fn())
        except (ValueError, KeyError, TypeError) as e:
            raise HTTPException(400, request_text(e))  # (errorhelp: what is missing)

    @r.get("/state")
    def state(job: str):
        prj, j = job_of(job)
        return call(lambda: fp.state(prj, j))

    @r.get("/mic")
    def mic(job: str, stem: str):
        prj, j = job_of(job)
        try:
            return _clean(fp.mic(prj, j, os.path.basename(stem)))
        except KeyError as e:
            raise HTTPException(404, str(e))

    @r.post("/edit")
    def edit(body: dict = Body(...)):
        prj, j = job_of(body.get("job"))
        return call(lambda: fp.set_mic(prj, j, os.path.basename(body["stem"]), body.get("edit") or {}))

    @r.post("/preview")
    def preview(body: dict = Body(...)):
        prj, j = job_of(body.get("job"))
        return call(lambda: fp.preview(prj, j, body.get("points") or []))

    @r.post("/threshold")
    def threshold(body: dict = Body(...)):
        prj, j = job_of(body.get("job"))
        th = body.get("threshold")
        return call(lambda: fp.set_threshold(prj, j, None if th in (None, "") else float(th), bool(body.get("clear"))))

    @r.post("/confirm")
    def confirm(body: dict = Body(...)):
        prj, j = job_of(body.get("job"))
        out = call(lambda: fp.confirm(prj, j))
        kick()                                       # jobs queued on it (Extract, FilamentNet) can run now
        return out

    @r.post("/reopen")
    def reopen(body: dict = Body(...)):
        prj, j = job_of(body.get("job"))
        return call(lambda: dict(job=fp.reopen(prj, j).name, status="waiting"))

    return r
