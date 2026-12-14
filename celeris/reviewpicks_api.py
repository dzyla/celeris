# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard endpoints of the ReviewPicks job (reviewpicks.py), for its review page (web/review.js):

    GET  /api/project/reviewpicks/state?job=          every micrograph (counts, CTF numbers, own threshold,
                                                      rejected / seen / edited), the threshold, score range, totals
    GET  /api/project/reviewpicks/mic?job=&stem=      one micrograph: pixel size, shape, display binning, the input's
                                                      candidates (xy, score, keep0, elig, manual) and the edits
    POST /api/project/reviewpicks/edit                {job, stem, edit: {th, off, on, add, reject, seen}}: saved as
                                                      the user goes (the micrograph's edits, replaced as a whole)
    POST /api/project/reviewpicks/threshold           {job, threshold (null: the input's picks), clear?}: every
                                                      micrograph's (clear: their own thresholds go)
    POST /api/project/reviewpicks/confirm             {job}: the picks table written, the job finished
    POST /api/project/reviewpicks/reopen              {job}: back to waiting (no job has used it yet)

The micrograph image is the dashboard's /api/project/micraw.png (micview.raw_png).
"""
from __future__ import annotations

import json
import os


def router(project_of, kick=lambda: None, scope=None):
    """The endpoints, with project_of() giving the open project (webapp's _prj), kick() waking the queue and scope the
    open project's identity for the tasks (webapp's _OpenScope, webtasks.endpoint)."""
    from fastapi import APIRouter, Body, Header, HTTPException
    from fastapi.responses import Response

    from . import reviewpicks as rp
    from . import webtasks
    from .figjson import _clean

    r = APIRouter(prefix="/api/project/reviewpicks")

    def job_of(name):
        prj = project_of()
        try:
            j = prj.job(name)
        except KeyError as e:
            raise HTTPException(404, str(e))
        if j.type != "ReviewPicks":
            raise HTTPException(400, f"{j.name} is not a Review picks job")
        return prj, j

    def call(fn):
        try:
            return _clean(fn())
        except (ValueError, KeyError, TypeError) as e:
            raise HTTPException(400, str(e))

    # (tasks: the first one reads the input's candidates - a minute from a busy hard disk the first time, before the
    # local cache had a copy - while the page says so instead of holding a connection; scoped to the open project:
    # webtasks.endpoint)
    WHAT = "reading the picking job's candidates"

    @r.get("/state")
    @webtasks.endpoint(what=WHAT, pool="review", scope=scope)
    def state(job: str, accept_encoding: str = Header("")):
        prj, j = job_of(job)
        out = call(lambda: rp.review(prj, j))
        try:                                         # the pictures from the first micrograph not seen on, copied to
            from . import micpreview                 # the local cache in the background (a slow disk only)
            ms = out.get("mics") or []
            i = next((k for k, m in enumerate(ms) if not m.get("seen")), 0)
            micpreview.fill(prj, j, [m["stem"] for m in ms[i:]])
        except Exception:                            # noqa: BLE001 - the page's state comes first
            pass
        body = json.dumps(out, separators=(",", ":")).encode()
        if len(body) > 32_768 and "gzip" in (accept_encoding or "").lower():     # (7,718 micrographs: 1.7 MB -> gzip
            import gzip                                                         # 1: ~0.3 MB, 1 s less on a slow link)
            return Response(gzip.compress(body, 1, mtime=0), media_type="application/json",
                            headers={"Content-Encoding": "gzip", "Vary": "Accept-Encoding"})
        return Response(body, media_type="application/json")

    @r.get("/mic")
    @webtasks.endpoint(what=WHAT, pool="review", scope=scope)
    def mic(job: str, stem: str):
        prj, j = job_of(job)
        try:
            return _clean(rp.mic(prj, j, os.path.basename(stem)))
        except KeyError as e:
            raise HTTPException(404, str(e))

    @r.post("/edit")
    def edit(body: dict = Body(...)):
        prj, j = job_of(body.get("job"))
        return call(lambda: rp.set_mic(prj, j, os.path.basename(body["stem"]), body.get("edit") or {}))

    @r.post("/threshold")
    def threshold(body: dict = Body(...)):
        prj, j = job_of(body.get("job"))
        th = body.get("threshold")
        return call(lambda: rp.set_threshold(prj, j, None if th in (None, "") else float(th), bool(body.get("clear"))))

    @r.post("/confirm")
    def confirm(body: dict = Body(...)):
        prj, j = job_of(body.get("job"))
        out = call(lambda: rp.confirm(prj, j))
        kick()                                       # jobs queued on it (Extract) can run now
        return out

    @r.post("/reopen")
    def reopen(body: dict = Body(...)):
        prj, j = job_of(body.get("job"))
        return call(lambda: dict(job=rp.reopen(prj, j).name, status="waiting"))

    return r
