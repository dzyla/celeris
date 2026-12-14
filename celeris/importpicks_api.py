# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard endpoint of the ImportPicks job (importpicks.py), for its page (web/pages.js stageImportPicks):

    POST /api/project/importpicks/confirm    {job}: a job waiting in preview queued again to write its picks (its run
                                             reads, matches, checks and writes them with the settings it has now)
"""
from __future__ import annotations


def router(project_of, kick=lambda: None):
    """The endpoint, with project_of() giving the open project (webapp's _prj) and kick() waking the queue."""
    from fastapi import APIRouter, Body, HTTPException

    from . import importpicks as ip

    r = APIRouter(prefix="/api/project/importpicks")

    @r.post("/confirm")
    def confirm(body: dict = Body(...)):
        prj = project_of()
        try:
            j = ip.confirm(prj, prj.job(body.get("job")))
        except KeyError as e:
            raise HTTPException(404, str(e))
        except ValueError as e:
            raise HTTPException(400, str(e))
        kick()
        return dict(job=j.name, status=j.status)

    return r
