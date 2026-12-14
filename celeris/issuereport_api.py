# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard endpoint of Report issue (issuereport.py), for the job page's button and ⋯ menu item (web/issuereport.js):

    GET /api/project/issuereport?job=&browser=     {title, body, url, cut, private, read_note, private_note, new_issue,
                                                     limit, cut_note}: the job's report, scrubbed, and its issues/new link

Read only; inside the dashboard's same-project check like every /api/project call.
"""
from __future__ import annotations


def router(project_of, job_of=None):
    """job_of(project, ref): the dashboard's job lookup from its catalog snapshot (webapp._job), else project.job."""
    from fastapi import APIRouter, HTTPException

    from . import issuereport

    r = APIRouter(prefix="/api/project")

    @r.get("/issuereport")
    def issue_report(job: str, browser: str = ""):
        prj = project_of()
        try:
            j = job_of(prj, job) if job_of is not None else prj.job(job)
        except KeyError as e:
            raise HTTPException(404, str(e))
        return issuereport.build(prj, j.id, browser=browser[:400])

    return r
