# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard endpoints of a job's run log read by line (logview.py), for the job page's Log panel (web/logview.js):

    GET /api/project/logview/index?job=                  lines, bytes, status, marks [[line, kind]] and counts per kind
    GET /api/project/logview/lines?job=&start=&count=    lines start .. start + count - 1 (count <= 2000)
    GET /api/project/logview/search?job=&q=              the lines holding q (case-insensitive), the first 20,000
    GET /api/project/logview/at?job=&t=                  the first line stamped at or after t (epoch seconds)

/api/project/log (the whole text from a byte offset) stays for the live tail and older pages.
"""
from __future__ import annotations


def router(project_of, job_of=None):
    """job_of(project, ref): the dashboard's job lookup from its catalog snapshot (webapp._job), else project.job."""
    from fastapi import APIRouter, HTTPException

    from . import logview as lv

    r = APIRouter(prefix="/api/project/logview")

    def ix_of(name):
        prj = project_of()
        try:
            j = job_of(prj, name) if job_of is not None else prj.job(name)
        except KeyError as e:
            raise HTTPException(404, str(e))
        root = getattr(prj, "root", None)
        if root is None:                             # (no project folder to contain it in: a test's stand-in)
            return lv.index(j.log_path), j
        from .filesend import check_open, served
        real = served(root, j.log_path)              # (through its links, and checked again on every open: filesend)
        return lv.index(j.log_path, check=lambda fd: check_open(root, fd, real)), j

    @r.get("/index")
    def index(job: str):
        ix, j = ix_of(job)
        return dict(lv.summary(ix), status=j.status)

    @r.get("/lines")
    def lines(job: str, start: int = 0, count: int = 500):
        ix, j = ix_of(job)
        count = max(0, min(int(count), 2000))
        return dict(start=max(0, min(int(start), ix.n)), lines=ix.lines(start, count), total=ix.n, status=j.status)

    @r.get("/search")
    def search(job: str, q: str = ""):
        ix, _ = ix_of(job)
        hits, total = ix.search(q[:500])
        return dict(q=q, hits=hits, total=total, capped=total > len(hits), lines=ix.n)

    @r.get("/at")
    def at(job: str, t: float):
        ix, _ = ix_of(job)
        return dict(line=ix.line_at_time(float(t)), lines=ix.n)

    return r
